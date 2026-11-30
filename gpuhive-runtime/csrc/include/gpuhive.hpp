#ifndef GPUHIVE_HPP
#define GPUHIVE_HPP

/**
 * GPUHive C++ User SDK (Header-Only)
 *
 * Mirrors Python's high-level transparent API (`gph.submit` / `gph.submit_custom`)
 * with low-latency in-process CUDA execution via `libgpuhive_exec.so`,
 * live PPO RL + Gate-1 scheduling via the GPUHive Decision Service, and
 * native C++ multi-node cluster dispatch (TCP & UDP) with automatic failover.
 */

#include "gpuhive_exec.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#ifdef __linux__
#include <malloc.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gph {

struct Tensor {
    std::vector<float> data;
    std::vector<int64_t> shape;

    Tensor() = default;
    Tensor(std::vector<int64_t> shp, float fill = 0.0f) : shape(std::move(shp)) {
        int64_t tot = 1;
        for (int64_t d : shape) tot *= std::max<int64_t>(0, d);
        if (shape.empty()) tot = 1;
        data.assign(static_cast<size_t>(tot), fill);
    }
    Tensor(std::vector<int64_t> shp, std::vector<float> buf)
        : data(std::move(buf)), shape(std::move(shp)) {}

    int64_t size() const { return static_cast<int64_t>(data.size()); }
    int ndim() const { return static_cast<int>(shape.size()); }
    float scalar() const { return data.empty() ? 0.0f : data[0]; }
};

using TensorMap = std::map<std::string, Tensor>;
using ParamMap = std::map<std::string, std::string>;

struct Decision {
    std::vector<int> selected_gpus = {0};
    std::map<std::string, double> work_distribution = {{"GPU0", 1.0}};
    int chunk_size = 1;
    int block_size = 256;
    std::string execution_mode = "single_device";
    std::string comm_path = "none";
    std::string config_hash;
    double decision_latency_ms = 0.0;
    bool has_override = false;
};

struct Metrics {
    double wall_time_ms = 0.0;
    double t_exec_ms = 0.0;
    double t_comm_ms = 0.0;
    double t_idle_ms = 0.0;
    double peak_vram_mb = 0.0;
    uint64_t checksum = 0;
    std::string hardware_mode = "CUDA_NCCL_NATIVE";
    std::vector<std::string> participating_nodes;
    std::map<std::string, double> node_latencies_ms;
    bool failover_triggered = false;
    std::vector<std::string> failed_nodes;
    Decision decision;
};

struct ClusterNodeInfo {
    int node_id = 0;
    std::string name;
    std::string host;
    int port = 8765;
    bool is_local = false;
    bool online = true;
    double free_mem_mb = 0.0;
};

inline Tensor randn(std::vector<int64_t> shape, uint32_t seed = 42) {
    Tensor t(shape, 0.0f);
    // Deterministic Box-Muller / fast PRNG
    uint32_t s = seed;
    for (size_t i = 0; i < t.data.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        float u1 = (static_cast<float>((s >> 8) & 0xFFFF) + 1.0f) / 65537.0f;
        s = s * 1664525u + 1013904223u;
        float u2 = static_cast<float>((s >> 8) & 0xFFFF) / 65536.0f;
        t.data[i] = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
    }
    return t;
}

inline Tensor linspace(float start, float stop, int64_t n) {
    Tensor t({n}, 0.0f);
    if (n <= 1) {
        if (n == 1) t.data[0] = start;
        return t;
    }
    double step = (static_cast<double>(stop) - start) / static_cast<double>(n - 1);
    for (int64_t i = 0; i < n; ++i) {
        t.data[static_cast<size_t>(i)] = static_cast<float>(start + step * i);
    }
    return t;
}

namespace detail {

// -------------------- Global Transport & Decision Socket Settings --------------------
inline std::string& transport_mode_ref() {
    static std::string mode = []() {
        const char* env = std::getenv("GPUHIVE_CPP_TRANSPORT");
        return env ? std::string(env) : std::string("tcp");
    }();
    return mode;
}

inline std::string& decision_sock_ref() {
    static std::string sp = []() {
        const char* env = std::getenv("GPUHIVE_RL_SOCK");
        return env ? std::string(env) : std::string("/tmp/gpuhive_rl.sock");
    }();
    return sp;
}

// -------------------- Minimal Self-Contained JSON Parser --------------------
struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<Json> aval;
    std::map<std::string, Json> oval;

    const Json& get(const std::string& k) const {
        static const Json null_j;
        if (type != OBJ) return null_j;
        auto it = oval.find(k);
        return (it == oval.end()) ? null_j : it->second;
    }
    double as_double(double def = 0.0) const {
        return (type == NUM) ? nval : def;
    }
    int64_t as_i64(int64_t def = 0) const {
        return (type == NUM) ? static_cast<int64_t>(std::llround(nval)) : def;
    }
    bool as_bool(bool def = false) const {
        return (type == BOOL) ? bval : def;
    }
    std::string as_str(const std::string& def = "") const {
        return (type == STR) ? sval : def;
    }

    static std::string escape(const std::string& s) {
        std::string out = "\"";
        for (unsigned char c : s) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        out.push_back('"');
        return out;
    }
};

struct JsonParser {
    const std::string& s;
    size_t i = 0;

    void skip() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    std::string parse_string() {
        ++i; // skip opening '"'
        std::string out;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return out;
            if (c == '\\' && i < s.size()) {
                char e = s[i++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u' && i + 4 <= s.size()) {
                    unsigned int code = 0;
                    std::sscanf(s.c_str() + i, "%4x", &code);
                    i += 4;
                    if (code < 0x80) out.push_back(static_cast<char>(code));
                    else out.push_back('?');
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }
    Json parse() {
        skip();
        if (i >= s.size()) return {};
        char c = s[i];
        if (c == '{') {
            Json j;
            j.type = Json::OBJ;
            ++i;
            skip();
            if (i < s.size() && s[i] == '}') { ++i; return j; }
            while (i < s.size()) {
                skip();
                std::string k = parse_string();
                skip();
                if (i < s.size() && s[i] == ':') ++i;
                j.oval[k] = parse();
                skip();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; break; }
                break;
            }
            return j;
        }
        if (c == '[') {
            Json j;
            j.type = Json::ARR;
            ++i;
            skip();
            if (i < s.size() && s[i] == ']') { ++i; return j; }
            while (i < s.size()) {
                j.aval.push_back(parse());
                skip();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; break; }
                break;
            }
            return j;
        }
        if (c == '"') {
            Json j;
            j.type = Json::STR;
            j.sval = parse_string();
            return j;
        }
        if (c == 't' && s.compare(i, 4, "true") == 0) {
            i += 4; Json j; j.type = Json::BOOL; j.bval = true; return j;
        }
        if (c == 'f' && s.compare(i, 5, "false") == 0) {
            i += 5; Json j; j.type = Json::BOOL; j.bval = false; return j;
        }
        if (c == 'n' && s.compare(i, 4, "null") == 0) {
            i += 4; return {};
        }
        char* endp = nullptr;
        double v = std::strtod(s.c_str() + i, &endp);
        i = static_cast<size_t>(endp - s.c_str());
        Json j;
        j.type = Json::NUM;
        j.nval = v;
        return j;
    }
};

inline Json parse_json(const std::string& raw) {
    JsonParser p{raw, 0};
    return p.parse();
}

// -------------------- TensorProtocol Wire Codec (NPY v1.0 + Big-Endian Frames) --------------------
inline void push_u32_be(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

inline void push_u64_be(std::vector<uint8_t>& out, uint64_t v) {
    for (int sh = 56; sh >= 0; sh -= 8) {
        out.push_back(static_cast<uint8_t>((v >> sh) & 0xFF));
    }
}

inline uint32_t read_u32_be(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline uint64_t read_u64_be(const uint8_t* p) {
    uint64_t v = 0;
    for (int k = 0; k < 8; ++k) v = (v << 8) | p[k];
    return v;
}

inline std::vector<uint8_t> encode_npy_f32(const Tensor& t) {
    std::ostringstream ss;
    ss << "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    if (t.shape.empty()) {
        ss << t.data.size() << ",";
    } else if (t.shape.size() == 1) {
        ss << t.shape[0] << ",";
    } else {
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << t.shape[i];
        }
    }
    ss << "), }";
    std::string dict = ss.str();
    // Pre-amble is 10 bytes (magic 6 + ver 2 + hlen 2); pad total header to multiple of 64 bytes
    size_t unpadded = 10 + dict.size() + 1;
    size_t pad = (64 - (unpadded % 64)) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');
    uint16_t hlen = static_cast<uint16_t>(dict.size());

    size_t payload_bytes = t.data.size() * sizeof(float);
    std::vector<uint8_t> npy(10 + hlen + payload_bytes);
    const uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 0x01, 0x00};
    std::memcpy(npy.data(), magic, 8);
    npy[8] = static_cast<uint8_t>(hlen & 0xFF);
    npy[9] = static_cast<uint8_t>((hlen >> 8) & 0xFF);
    std::memcpy(npy.data() + 10, dict.data(), hlen);
    if (payload_bytes > 0) {
        std::memcpy(npy.data() + 10 + hlen, t.data.data(), payload_bytes);
    }
    return npy;
}

inline Tensor decode_npy_f32(const uint8_t* ptr, size_t len) {
    if (len < 10 || ptr[0] != 0x93 || std::memcmp(ptr + 1, "NUMPY", 5) != 0) {
        throw std::runtime_error("Invalid NPY header from worker");
    }
    uint8_t major = ptr[6];
    size_t hdr_off = 0;
    size_t hlen = 0;
    if (major == 1) {
        hlen = static_cast<size_t>(ptr[8]) | (static_cast<size_t>(ptr[9]) << 8);
        hdr_off = 10;
    } else {
        if (len < 12) throw std::runtime_error("Truncated NPY v2 header");
        hlen = static_cast<size_t>(ptr[8]) | (static_cast<size_t>(ptr[9]) << 8) |
               (static_cast<size_t>(ptr[10]) << 16) | (static_cast<size_t>(ptr[11]) << 24);
        hdr_off = 12;
    }
    std::string hdr(reinterpret_cast<const char*>(ptr + hdr_off), hlen);
    Tensor out;
    // Parse 'shape': (...)
    auto pos = hdr.find("'shape'");
    if (pos != std::string::npos) {
        auto lp = hdr.find('(', pos);
        auto rp = hdr.find(')', lp);
        if (lp != std::string::npos && rp != std::string::npos) {
            std::string shp_s = hdr.substr(lp + 1, rp - lp - 1);
            std::stringstream sstream(shp_s);
            std::string tok;
            while (std::getline(sstream, tok, ',')) {
                size_t a = tok.find_first_not_of(" \t");
                if (a != std::string::npos) {
                    out.shape.push_back(std::stoll(tok.substr(a)));
                }
            }
        }
    }
    size_t data_off = hdr_off + hlen;
    size_t rem_bytes = (len > data_off) ? (len - data_off) : 0;
    bool is_f64 = (hdr.find("<f8") != std::string::npos || hdr.find("float64") != std::string::npos);
    if (is_f64) {
        size_t n = rem_bytes / sizeof(double);
        out.data.resize(n);
        const double* src = reinterpret_cast<const double*>(ptr + data_off);
        for (size_t k = 0; k < n; ++k) out.data[k] = static_cast<float>(src[k]);
    } else {
        size_t n = rem_bytes / sizeof(float);
        out.data.resize(n);
        if (n > 0) std::memcpy(out.data.data(), ptr + data_off, n * sizeof(float));
    }
    return out;
}

inline std::vector<uint8_t> serialize_tensors(
    const TensorMap& tensors,
    const std::string& metadata_json
) {
    std::vector<uint8_t> out;
    out.reserve(metadata_json.size() + 1024);
    push_u32_be(out, static_cast<uint32_t>(metadata_json.size()));
    out.insert(out.end(), metadata_json.begin(), metadata_json.end());
    push_u32_be(out, static_cast<uint32_t>(tensors.size()));
    for (const auto& [name, arr] : tensors) {
        push_u32_be(out, static_cast<uint32_t>(name.size()));
        out.insert(out.end(), name.begin(), name.end());
        auto npy = encode_npy_f32(arr);
        push_u64_be(out, static_cast<uint64_t>(npy.size()));
        out.insert(out.end(), npy.begin(), npy.end());
    }
    return out;
}

inline std::pair<TensorMap, Json> deserialize_tensors(const std::vector<uint8_t>& buf) {
    size_t off = 0;
    if (buf.size() < 8) throw std::runtime_error("Truncated TensorProtocol frame");
    uint32_t meta_len = read_u32_be(buf.data() + off);
    off += 4;
    if (off + meta_len + 4 > buf.size()) throw std::runtime_error("Corrupt TensorProtocol metadata");
    std::string meta_str(reinterpret_cast<const char*>(buf.data() + off), meta_len);
    off += meta_len;
    uint32_t num_tensors = read_u32_be(buf.data() + off);
    off += 4;

    TensorMap tensors;
    for (uint32_t i = 0; i < num_tensors; ++i) {
        uint32_t nlen = read_u32_be(buf.data() + off);
        off += 4;
        std::string name(reinterpret_cast<const char*>(buf.data() + off), nlen);
        off += nlen;
        uint64_t alen = read_u64_be(buf.data() + off);
        off += 8;
        tensors[name] = decode_npy_f32(buf.data() + off, static_cast<size_t>(alen));
        off += static_cast<size_t>(alen);
    }
    return {std::move(tensors), parse_json(meta_str)};
}

// -------------------- TCP HTTP/1.1 & UDP Worker Transports --------------------
inline void send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) throw std::runtime_error("Socket send failed");
        sent += static_cast<size_t>(n);
    }
}

inline std::vector<uint8_t> tcp_post_execute(
    const std::string& host,
    int port,
    const std::vector<uint8_t>& payload
) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket() failed");
    int nodelay = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    struct timeval tv{300, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        throw std::runtime_error("Invalid worker IP: " + host);
    }
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("TCP connect refused: " + host + ":" + std::to_string(port));
    }

    std::ostringstream hdr;
    hdr << "POST /api/execute HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: application/octet-stream\r\n"
        << "Content-Length: " << payload.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string hstr = hdr.str();
    try {
        send_all(fd, hstr.data(), hstr.size());
        send_all(fd, payload.data(), payload.size());
    } catch (...) {
        ::close(fd);
        throw;
    }

    std::vector<uint8_t> raw;
    raw.reserve(65536);
    uint8_t tmp[65536];
    while (true) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            ::close(fd);
            throw std::runtime_error("TCP recv error from " + host);
        }
        if (n == 0) break;
        raw.insert(raw.end(), tmp, tmp + n);
    }
    ::close(fd);

    // Split HTTP headers & body
    const char* marker = "\r\n\r\n";
    auto it = std::search(raw.begin(), raw.end(), marker, marker + 4);
    if (it == raw.end()) throw std::runtime_error("Malformed HTTP response from worker");
    std::string head(raw.begin(), it);
    if (head.find(" 200 ") == std::string::npos) {
        throw std::runtime_error("Worker HTTP error: " + head.substr(0, 120));
    }
    return std::vector<uint8_t>(it + 4, raw.end());
}

// Reliable Windowed-Burst Selective-NACK UDP Client (matches udp_transport.py)
inline std::atomic<uint32_t>& udp_msg_seq() {
    static std::atomic<uint32_t> seq{1000};
    return seq;
}

inline std::vector<uint8_t> udp_post_execute(
    const std::string& host,
    int udp_port,
    const std::vector<uint8_t>& payload
) {
    constexpr uint8_t PT_INIT = 1, PT_INIT_ACK = 2, PT_DATA = 3, PT_SYNC = 4, PT_WIN_ACK = 5, PT_WIN_NACK = 6, PT_ERR = 7;
    constexpr uint32_t CHUNK_SZ = 1400;
    constexpr uint32_t WIN_CHUNKS = 512;

    int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) throw std::runtime_error("UDP socket() failed");
    int buf4m = 4 * 1024 * 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf4m, sizeof(buf4m));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf4m, sizeof(buf4m));

    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = INADDR_ANY;
    local.sin_port = 0;
    ::bind(fd, reinterpret_cast<sockaddr*>(&local), sizeof(local));

    sockaddr_in peer{};
    peer.sin_family = AF_INET;
    peer.sin_port = htons(static_cast<uint16_t>(udp_port));
    if (::inet_pton(AF_INET, host.c_str(), &peer.sin_addr) != 1) {
        ::close(fd);
        throw std::runtime_error("Invalid UDP IP: " + host);
    }

    uint32_t msg_id = udp_msg_seq().fetch_add(1);
    uint64_t total_bytes = payload.size();
    uint32_t total_chunks = (total_bytes == 0) ? 0 : static_cast<uint32_t>((total_bytes + CHUNK_SZ - 1) / CHUNK_SZ);

    struct timeval tv_init{0, 250000};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv_init, sizeof(tv_init));

    // 1. Send INIT (18 bytes: !B I Q I B)
    uint8_t init_pkt[18];
    init_pkt[0] = PT_INIT;
    auto put32 = [](uint8_t* p, uint32_t v) {
        p[0] = (v >> 24) & 0xFF; p[1] = (v >> 16) & 0xFF; p[2] = (v >> 8) & 0xFF; p[3] = v & 0xFF;
    };
    auto put64 = [](uint8_t* p, uint64_t v) {
        for (int k = 0; k < 8; ++k) p[k] = static_cast<uint8_t>((v >> (56 - 8 * k)) & 0xFF);
    };
    put32(init_pkt + 1, msg_id);
    put64(init_pkt + 5, total_bytes);
    put32(init_pkt + 13, CHUNK_SZ);
    init_pkt[17] = 0; // kind=0 (exec, 1400B)

    uint8_t rxbuf[65536];
    int tries = 0;
    while (true) {
        ::sendto(fd, init_pkt, sizeof(init_pkt), 0, reinterpret_cast<sockaddr*>(&peer), sizeof(peer));
        ssize_t n = ::recvfrom(fd, rxbuf, sizeof(rxbuf), 0, nullptr, nullptr);
        if (n >= 5 && rxbuf[0] == PT_INIT_ACK && read_u32_be(rxbuf + 1) == msg_id) break;
        if (++tries > 20) {
            ::close(fd);
            throw std::runtime_error("UDP INIT timeout to " + host + ":" + std::to_string(udp_port));
        }
    }

    // 2. Send windowed bursts
    std::vector<uint8_t> pkt(9 + CHUNK_SZ);
    uint32_t win_start = 0;
    while (win_start < total_chunks) {
        uint32_t win_end = std::min(total_chunks, win_start + WIN_CHUNKS);
        std::vector<uint32_t> pending;
        pending.reserve(win_end - win_start);
        for (uint32_t s = win_start; s < win_end; ++s) pending.push_back(s);

        while (!pending.empty()) {
            for (uint32_t seq : pending) {
                uint64_t off = static_cast<uint64_t>(seq) * CHUNK_SZ;
                size_t plen = static_cast<size_t>(std::min<uint64_t>(CHUNK_SZ, total_bytes - off));
                pkt[0] = PT_DATA;
                put32(pkt.data() + 1, msg_id);
                put32(pkt.data() + 5, seq);
                std::memcpy(pkt.data() + 9, payload.data() + off, plen);
                ::sendto(fd, pkt.data(), 9 + plen, 0, reinterpret_cast<sockaddr*>(&peer), sizeof(peer));
            }
            uint8_t sync_pkt[13];
            sync_pkt[0] = PT_SYNC;
            put32(sync_pkt + 1, msg_id);
            put32(sync_pkt + 5, win_start);
            put32(sync_pkt + 9, win_end);
            ::sendto(fd, sync_pkt, sizeof(sync_pkt), 0, reinterpret_cast<sockaddr*>(&peer), sizeof(peer));

            bool got_reply = false;
            int stries = 0;
            while (!got_reply) {
                ssize_t n = ::recvfrom(fd, rxbuf, sizeof(rxbuf), 0, nullptr, nullptr);
                if (n < 0) {
                    if (++stries > 120) {
                        ::close(fd);
                        throw std::runtime_error("UDP SYNC timeout sending to " + host);
                    }
                    ::sendto(fd, sync_pkt, sizeof(sync_pkt), 0, reinterpret_cast<sockaddr*>(&peer), sizeof(peer));
                    continue;
                }
                if (n >= 9 && rxbuf[0] == PT_WIN_ACK && read_u32_be(rxbuf + 1) == msg_id && read_u32_be(rxbuf + 5) == win_end) {
                    pending.clear();
                    got_reply = true;
                } else if (n >= 7 && rxbuf[0] == PT_WIN_NACK && read_u32_be(rxbuf + 1) == msg_id) {
                    uint16_t cnt = (static_cast<uint16_t>(rxbuf[5]) << 8) | rxbuf[6];
                    pending.clear();
                    for (uint16_t k = 0; k < cnt && (7 + (k + 1) * 4 <= n); ++k) {
                        pending.push_back(read_u32_be(rxbuf + 7 + k * 4));
                    }
                    got_reply = true;
                }
            }
        }
        win_start = win_end;
    }

    // 3. Receive response blob (allow up to 300s for large remote kernel compute)
    struct timeval tv_rx{300, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv_rx, sizeof(tv_rx));
    uint64_t resp_bytes = 0;
    uint32_t resp_chunk_sz = 1400;
    sockaddr_in rpeer{};
    socklen_t rlen = sizeof(rpeer);
    while (true) {
        ssize_t n = ::recvfrom(fd, rxbuf, sizeof(rxbuf), 0, reinterpret_cast<sockaddr*>(&rpeer), &rlen);
        if (n < 0) {
            ::close(fd);
            throw std::runtime_error("UDP response INIT timeout from " + host);
        }
        if (n >= 5 && rxbuf[0] == PT_ERR && read_u32_be(rxbuf + 1) == msg_id) {
            std::string err(reinterpret_cast<char*>(rxbuf + 5), static_cast<size_t>(n - 5));
            ::close(fd);
            throw std::runtime_error("Worker UDP error: " + err);
        }
        if (n >= 18 && rxbuf[0] == PT_INIT && read_u32_be(rxbuf + 1) == msg_id) {
            resp_bytes = read_u64_be(rxbuf + 5);
            resp_chunk_sz = read_u32_be(rxbuf + 13);
            uint8_t ack[5];
            ack[0] = PT_INIT_ACK;
            put32(ack + 1, msg_id);
            ::sendto(fd, ack, 5, 0, reinterpret_cast<sockaddr*>(&rpeer), rlen);
            break;
        }
    }

    uint32_t resp_chunks = (resp_bytes == 0) ? 0 : static_cast<uint32_t>((resp_bytes + resp_chunk_sz - 1) / resp_chunk_sz);
    std::vector<uint8_t> out_buf(static_cast<size_t>(resp_bytes));
    std::vector<uint8_t> got(resp_chunks, 0);
    uint32_t received_count = 0;

    while (true) {
        ssize_t n = ::recvfrom(fd, rxbuf, sizeof(rxbuf), 0, reinterpret_cast<sockaddr*>(&rpeer), &rlen);
        if (n < 0) {
            ::close(fd);
            throw std::runtime_error("UDP response DATA timeout from " + host);
        }
        if (n >= 18 && rxbuf[0] == PT_INIT && read_u32_be(rxbuf + 1) == msg_id) {
            uint8_t ack[5]; ack[0] = PT_INIT_ACK; put32(ack + 1, msg_id);
            ::sendto(fd, ack, 5, 0, reinterpret_cast<sockaddr*>(&rpeer), rlen);
        } else if (n >= 9 && rxbuf[0] == PT_DATA && read_u32_be(rxbuf + 1) == msg_id) {
            uint32_t seq = read_u32_be(rxbuf + 5);
            if (seq < resp_chunks && !got[seq]) {
                uint64_t off = static_cast<uint64_t>(seq) * resp_chunk_sz;
                std::memcpy(out_buf.data() + off, rxbuf + 9, static_cast<size_t>(n - 9));
                got[seq] = 1;
                ++received_count;
            }
        } else if (n >= 13 && rxbuf[0] == PT_SYNC && read_u32_be(rxbuf + 1) == msg_id) {
            uint32_t ws = read_u32_be(rxbuf + 5);
            uint32_t we = std::min(resp_chunks, read_u32_be(rxbuf + 9));
            std::vector<uint32_t> missing;
            for (uint32_t s = ws; s < we; ++s) {
                if (!got[s]) missing.push_back(s);
            }
            if (missing.empty()) {
                uint8_t ack[9]; ack[0] = PT_WIN_ACK; put32(ack + 1, msg_id); put32(ack + 5, we);
                ::sendto(fd, ack, 9, 0, reinterpret_cast<sockaddr*>(&rpeer), rlen);
                if (we >= resp_chunks && received_count == resp_chunks) {
                    ::close(fd);
                    return out_buf;
                }
            } else {
                uint16_t cnt = static_cast<uint16_t>(std::min<size_t>(340, missing.size()));
                std::vector<uint8_t> npkt(7 + cnt * 4);
                npkt[0] = PT_WIN_NACK;
                put32(npkt.data() + 1, msg_id);
                npkt[5] = static_cast<uint8_t>((cnt >> 8) & 0xFF);
                npkt[6] = static_cast<uint8_t>(cnt & 0xFF);
                for (uint16_t k = 0; k < cnt; ++k) put32(npkt.data() + 7 + k * 4, missing[k]);
                ::sendto(fd, npkt.data(), npkt.size(), 0, reinterpret_cast<sockaddr*>(&rpeer), rlen);
            }
        }
    }
}

// -------------------- Persistent Decision Plane UNIX Client --------------------
class Runtime {
public:
    static Runtime& instance() {
        static Runtime r;
        return r;
    }

    Json decision_rpc(const std::string& json_req) {
        std::lock_guard<std::mutex> lk(ipc_mu_);
        ensure_connected();
        std::string msg = json_req + "\n";
        if (::send(ipc_fd_, msg.data(), msg.size(), MSG_NOSIGNAL) < 0) {
            reconnect();
            if (::send(ipc_fd_, msg.data(), msg.size(), MSG_NOSIGNAL) < 0) {
                throw std::runtime_error("Failed sending to GPUHive RL Decision Service");
            }
        }
        std::string line;
        char buf[4096];
        while (true) {
            auto nl = rx_pending_.find('\n');
            if (nl != std::string::npos) {
                line = rx_pending_.substr(0, nl);
                rx_pending_.erase(0, nl + 1);
                break;
            }
            ssize_t n = ::recv(ipc_fd_, buf, sizeof(buf), 0);
            if (n <= 0) {
                reconnect();
                throw std::runtime_error("Lost connection to GPUHive RL Decision Service");
            }
            rx_pending_.append(buf, static_cast<size_t>(n));
        }
        return parse_json(line);
    }

    int (*resolve_custom(const std::string& so_path, const std::string& sym))(const float*, float*, int64_t) {
        std::lock_guard<std::mutex> lk(dl_mu_);
        void* handle = nullptr;
        auto it = dl_cache_.find(so_path);
        if (it == dl_cache_.end()) {
            handle = ::dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!handle) throw std::runtime_error(std::string("dlopen failed: ") + ::dlerror());
            dl_cache_[so_path] = handle;
        } else {
            handle = it->second;
        }
        void* fn = ::dlsym(handle, sym.c_str());
        if (!fn) throw std::runtime_error("dlsym failed for " + sym);
        return reinterpret_cast<int (*)(const float*, float*, int64_t)>(fn);
    }

    std::string backend_name() const { return backend_name_; }

private:
    Runtime() {
#ifdef __linux__
        // Keep intermediate tensor buffers in brk/heap instead of repeated mmap/page-fault cycles
        ::mallopt(M_MMAP_THRESHOLD, 128 * 1024 * 1024);
        ::mallopt(M_TRIM_THRESHOLD, -1);
#endif
        int cnt = 0;
        gpuhive_init_devices(&cnt);
        const char* bname = gpuhive_get_backend_name();
        backend_name_ = bname ? std::string(bname) : "CUDA_NCCL_NATIVE";
    }
    ~Runtime() {
        if (ipc_fd_ >= 0) ::close(ipc_fd_);
    }

    void reconnect() {
        if (ipc_fd_ >= 0) ::close(ipc_fd_);
        ipc_fd_ = -1;
        rx_pending_.clear();
        ensure_connected();
    }

    void ensure_connected() {
        if (ipc_fd_ >= 0) return;
        ipc_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (ipc_fd_ < 0) throw std::runtime_error("AF_UNIX socket() failed");
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        const std::string& sp = decision_sock_ref();
        std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sp.c_str());
        if (::connect(ipc_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(ipc_fd_);
            ipc_fd_ = -1;
            throw std::runtime_error(
                "Cannot connect to GPUHive RL Decision Service at " + sp +
                " (start via: python -m gpuhive_runtime.cluster.decision_service)"
            );
        }
    }

    int ipc_fd_ = -1;
    std::string rx_pending_;
    std::string backend_name_;
    std::mutex ipc_mu_;
    std::mutex dl_mu_;
    std::map<std::string, void*> dl_cache_;
};

// -------------------- Decision & Partition Helpers --------------------
inline Decision parse_decision(const Json& dj, bool is_override) {
    Decision d;
    d.has_override = is_override;
    const auto& sg = dj.get("selected_gpus");
    if (sg.type == Json::ARR && !sg.aval.empty()) {
        d.selected_gpus.clear();
        for (const auto& x : sg.aval) d.selected_gpus.push_back(static_cast<int>(x.as_i64(0)));
    }
    const auto& wd = dj.get("work_distribution");
    if (wd.type == Json::OBJ && !wd.oval.empty()) {
        d.work_distribution.clear();
        for (const auto& [k, v] : wd.oval) d.work_distribution[k] = v.as_double(0.0);
    }
    d.chunk_size = std::max(1, static_cast<int>(dj.get("chunk_size").as_i64(1)));
    d.block_size = static_cast<int>(dj.get("block_size").as_i64(256));
    d.execution_mode = dj.get("execution_mode").as_str("single_device");
    d.comm_path = dj.get("comm_path").as_str("none");
    d.config_hash = dj.get("config_hash").as_str();
    d.decision_latency_ms = dj.get("decision_latency_ms").as_double(0.0);
    return d;
}

inline std::vector<ClusterNodeInfo> parse_nodes(const Json& nj) {
    std::vector<ClusterNodeInfo> out;
    if (nj.type != Json::ARR) return out;
    for (const auto& item : nj.aval) {
        ClusterNodeInfo n;
        n.node_id = static_cast<int>(item.get("node_id").as_i64(0));
        n.name = item.get("name").as_str();
        n.host = item.get("host").as_str();
        n.port = static_cast<int>(item.get("port").as_i64(8765));
        n.is_local = item.get("is_local").as_bool(false);
        n.free_mem_mb = item.get("free_mem_mb").as_double(0.0);
        n.online = true;
        out.push_back(std::move(n));
    }
    std::sort(out.begin(), out.end(), [](const ClusterNodeInfo& a, const ClusterNodeInfo& b) {
        return a.node_id < b.node_id;
    });
    return out;
}

inline std::string decision_to_json(const Decision& d, bool worker_slice = false) {
    std::ostringstream os;
    os << "{\"selected_gpus\": [";
    for (size_t i = 0; i < d.selected_gpus.size(); ++i) {
        if (i > 0) os << ", ";
        os << d.selected_gpus[i];
    }
    os << "], \"work_distribution\": {";
    size_t idx = 0;
    for (const auto& [k, v] : d.work_distribution) {
        if (idx++ > 0) os << ", ";
        os << Json::escape(k) << ": " << v;
    }
    os << "}, \"chunk_size\": " << d.chunk_size
       << ", \"block_size\": " << d.block_size
       << ", \"execution_mode\": " << Json::escape(d.execution_mode)
       << ", \"comm_path\": " << Json::escape(d.comm_path);
    if (!d.config_hash.empty()) os << ", \"config_hash\": " << Json::escape(d.config_hash);
    if (worker_slice) os << ", \"_worker_slice\": true";
    os << "}";
    return os.str();
}

inline TaskConfig build_task_config(const Decision& dec, int64_t total_rows, KernelClassCode kclass) {
    TaskConfig cfg{};
    cfg.kernel_class = kclass;
    cfg.chunk_size = std::max(1, dec.chunk_size);
    if (dec.execution_mode == "single_device" || dec.execution_mode == "single_gpu") {
        cfg.execution_mode = EXEC_MODE_SINGLE_GPU;
    } else if (dec.execution_mode == "pipeline_parallel") {
        cfg.execution_mode = EXEC_MODE_PIPELINE_PARALLEL;
    } else if (dec.execution_mode == "hybrid_chunked") {
        cfg.execution_mode = EXEC_MODE_HYBRID_CHUNKED;
    } else {
        cfg.execution_mode = (dec.selected_gpus.size() > 1) ? EXEC_MODE_DATA_PARALLEL : EXEC_MODE_SINGLE_GPU;
    }

    if (dec.comm_path == "pcie_p2p" || dec.comm_path == "nvlink_p2p") cfg.comm_path = COMM_NVLINK_P2P;
    else if (dec.comm_path == "nccl_collective" || dec.comm_path == "nccl_ring") cfg.comm_path = COMM_NCCL_RING;
    else if (dec.comm_path == "none") cfg.comm_path = COMM_NONE;
    else cfg.comm_path = COMM_HOST_STAGED;

    std::vector<int> devs = dec.selected_gpus.empty() ? std::vector<int>{0} : dec.selected_gpus;
    if (devs.size() > GPUHIVE_MAX_DEVICES) devs.resize(GPUHIVE_MAX_DEVICES);
    cfg.num_devices = static_cast<int>(devs.size());

    std::vector<double> shares;
    shares.reserve(devs.size());
    double ssum = 0.0;
    for (int g : devs) {
        double v = -1.0;
        std::string keys[3] = {"GPU" + std::to_string(g), "gpu_" + std::to_string(g), std::to_string(g)};
        for (const auto& k : keys) {
            auto it = dec.work_distribution.find(k);
            if (it != dec.work_distribution.end()) {
                v = std::max(0.0, it->second);
                break;
            }
        }
        if (v < 0.0) v = 1.0 / static_cast<double>(devs.size());
        shares.push_back(v);
        ssum += v;
    }
    if (ssum <= 0.0) {
        std::fill(shares.begin(), shares.end(), 1.0 / static_cast<double>(devs.size()));
    } else {
        for (double& v : shares) v /= ssum;
    }

    std::vector<double> exact(devs.size());
    std::vector<int64_t> counts(devs.size());
    int64_t assigned = 0;
    for (size_t i = 0; i < devs.size(); ++i) {
        exact[i] = static_cast<double>(total_rows) * shares[i];
        counts[i] = static_cast<int64_t>(std::floor(exact[i]));
        assigned += counts[i];
    }
    int64_t rem = total_rows - assigned;
    if (rem > 0) {
        std::vector<size_t> order(devs.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return (exact[a] - counts[a]) > (exact[b] - counts[b]);
        });
        for (int64_t k = 0; k < rem && k < static_cast<int64_t>(order.size()); ++k) {
            counts[order[k]] += 1;
        }
    }

    int64_t off = 0;
    for (size_t i = 0; i < devs.size(); ++i) {
        cfg.devices[i].device_id = devs[i];
        cfg.devices[i].work_share = shares[i];
        cfg.devices[i].row_offset = off;
        cfg.devices[i].num_rows = counts[i];
        cfg.devices[i].stream_id = static_cast<int>(i);
        off += counts[i];
    }
    std::snprintf(cfg.config_hash, sizeof(cfg.config_hash), "%s", dec.config_hash.c_str());
    return cfg;
}

inline std::vector<int64_t> compute_node_counts(
    const Decision& dec,
    const std::vector<ClusterNodeInfo>& nodes,
    int64_t total_units
) {
    size_t n = nodes.size();
    std::vector<double> raw(n, 0.0);
    std::vector<int> sel = dec.selected_gpus.empty() ? std::vector<int>{0} : dec.selected_gpus;
    bool has_wd = !dec.work_distribution.empty();
    for (size_t i = 0; i < n; ++i) {
        int nid = nodes[i].node_id;
        if (std::find(sel.begin(), sel.end(), nid) == sel.end()) continue;
        double v = -1.0;
        std::string keys[3] = {"GPU" + std::to_string(nid), "gpu_" + std::to_string(nid), std::to_string(nid)};
        for (const auto& k : keys) {
            auto it = dec.work_distribution.find(k);
            if (it != dec.work_distribution.end()) {
                v = std::max(0.0, it->second);
                break;
            }
        }
        if (v < 0.0) v = has_wd ? 0.0 : (1.0 / static_cast<double>(sel.size()));
        raw[i] = v;
    }
    double rsum = std::accumulate(raw.begin(), raw.end(), 0.0);
    if (rsum <= 0.0) {
        raw[0] = 1.0;
        rsum = 1.0;
    }
    std::vector<double> exact(n);
    std::vector<int64_t> counts(n, 0);
    int64_t sum_c = 0;
    for (size_t i = 0; i < n; ++i) {
        exact[i] = static_cast<double>(total_units) * (raw[i] / rsum);
        counts[i] = static_cast<int64_t>(std::floor(exact[i]));
        sum_c += counts[i];
    }
    int64_t rem = total_units - sum_c;
    if (rem > 0) {
        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return (exact[a] - counts[a]) > (exact[b] - counts[b]);
        });
        for (int64_t k = 0; k < rem && k < static_cast<int64_t>(order.size()); ++k) {
            counts[order[k]] += 1;
        }
    }
    return counts;
}

inline Tensor slice_dim0(const Tensor& t, int64_t row_start, int64_t row_end) {
    int64_t count = std::max<int64_t>(0, row_end - row_start);
    if (t.shape.empty() || t.shape.size() == 1) {
        Tensor s({count}, std::vector<float>(t.data.begin() + row_start, t.data.begin() + row_end));
        return s;
    }
    int64_t stride = t.size() / std::max<int64_t>(1, t.shape[0]);
    std::vector<int64_t> nshp = t.shape;
    nshp[0] = count;
    std::vector<float> buf(
        t.data.begin() + static_cast<size_t>(row_start * stride),
        t.data.begin() + static_cast<size_t>(row_end * stride)
    );
    return Tensor(std::move(nshp), std::move(buf));
}

inline std::pair<Tensor, Metrics> execute_local_workload(
    const std::string& wl,
    const TensorMap& inputs,
    const ParamMap& params,
    const Decision& dec
) {
    auto& rt = Runtime::instance();
    TelemetryMetrics tm{};
    Tensor out;

    if (wl == "matmul" || wl == "gemm") {
        const auto& A = inputs.at("A");
        const auto& B = inputs.at("B");
        int64_t M = A.shape[0], K = A.shape[1], N = B.shape[1];
        out = Tensor({M, N}, 0.0f);
        TaskConfig cfg = build_task_config(dec, M, KERNEL_MATMUL);
        int rc = gpuhive_execute_matmul(A.data.data(), B.data.data(), out.data.data(), M, N, K, &cfg, &tm);
        if (rc != 0) throw std::runtime_error("gpuhive_execute_matmul failed rc=" + std::to_string(rc));
    } else if (wl == "conv2d" || wl == "convolution") {
        const auto& in_t = inputs.count("input") ? inputs.at("input") : inputs.at("in");
        const auto& f_t = inputs.count("filter") ? inputs.at("filter") : inputs.at("kernel");
        int64_t B = in_t.shape[0], H = in_t.shape[1], W = in_t.shape[2], C = in_t.shape[3];
        int64_t KH = f_t.shape[0], KW = f_t.shape[1], OC = f_t.shape[3];
        int64_t OH = H - KH + 1, OW = W - KW + 1;
        out = Tensor({B, OH, OW, OC}, 0.0f);
        TaskConfig cfg = build_task_config(dec, B, KERNEL_CONV2D);
        int rc = gpuhive_execute_conv2d(in_t.data.data(), f_t.data.data(), out.data.data(), B, H, W, C, OC, KH, KW, &cfg, &tm);
        if (rc != 0) throw std::runtime_error("gpuhive_execute_conv2d failed rc=" + std::to_string(rc));
    } else if (wl == "stencil" || wl == "stencil2d") {
        const auto& grid = inputs.count("input") ? inputs.at("input") : inputs.at("grid");
        int64_t H = grid.shape[0], W = grid.shape[1];
        int64_t iters = params.count("iterations") ? std::stoll(params.at("iterations")) : 1;
        out = Tensor({H, W}, 0.0f);
        TaskConfig cfg = build_task_config(dec, H, KERNEL_STENCIL);
        int rc = gpuhive_execute_stencil(grid.data.data(), out.data.data(), W, H, iters, &cfg, &tm);
        if (rc != 0) throw std::runtime_error("gpuhive_execute_stencil failed rc=" + std::to_string(rc));
    } else if (wl == "reduce" || wl == "reduction") {
        const auto& arr = inputs.count("input") ? inputs.at("input") : inputs.at("x");
        std::string op = params.count("op") ? params.at("op") : "sum";
        int rop = (op == "max" || op == "MAX") ? 1 : 0;
        float val = 0.0f;
        TaskConfig cfg = build_task_config(dec, arr.size(), KERNEL_REDUCE);
        int rc = gpuhive_execute_reduce(arr.data.data(), &val, arr.size(), rop, &cfg, &tm);
        if (rc != 0) throw std::runtime_error("gpuhive_execute_reduce failed rc=" + std::to_string(rc));
        out = Tensor({1}, {val});
    } else if (wl == "batched_infer" || wl == "inference" || wl == "infer") {
        const auto& x = inputs.count("input") ? inputs.at("input") : inputs.at("x");
        const auto& w = inputs.count("weights") ? inputs.at("weights") : inputs.at("w");
        const float* bptr = inputs.count("bias") ? inputs.at("bias").data.data() : nullptr;
        int64_t B = x.shape[0], ID = x.shape[1], OD = w.shape[1];
        out = Tensor({B, OD}, 0.0f);
        TaskConfig cfg = build_task_config(dec, B, KERNEL_BATCHED_INFER);
        int rc = gpuhive_execute_batched_infer(x.data.data(), w.data.data(), bptr, out.data.data(), B, ID, OD, &cfg, &tm);
        if (rc != 0) throw std::runtime_error("gpuhive_execute_batched_infer failed rc=" + std::to_string(rc));
    } else {
        throw std::runtime_error("Unsupported workload: " + wl);
    }

    Metrics m;
    m.wall_time_ms = tm.total_wall_time_ms;
    m.t_exec_ms = tm.t_exec_ms;
    m.t_comm_ms = tm.t_comm_ms;
    m.t_idle_ms = tm.t_idle_ms;
    m.peak_vram_mb = tm.peak_vram_mb;
    m.checksum = tm.checksum;
    m.hardware_mode = rt.backend_name();
    m.decision = dec;
    m.participating_nodes = {"gpuhive1"};
    return {std::move(out), std::move(m)};
}

inline std::vector<uint8_t> dispatch_remote_bytes(const ClusterNodeInfo& node, const std::vector<uint8_t>& payload) {
    if (transport_mode_ref() == "udp") {
        int udp_port = node.port + 1; // 8766 when worker is 8765
        return udp_post_execute(node.host, udp_port, payload);
    }
    return tcp_post_execute(node.host, node.port, payload);
}

inline std::pair<Tensor, Metrics> dispatch_cluster_workload(
    const std::string& wl,
    const TensorMap& inputs,
    const ParamMap& params,
    const Decision& dec,
    const std::vector<ClusterNodeInfo>& all_nodes,
    int failover_depth = 0,
    std::vector<std::string> failed_accum = {}
) {
    bool is_stencil = (wl == "stencil" || wl == "stencil2d");
    bool is_reduce = (wl == "reduce" || wl == "reduction");
    int64_t stencil_iters = is_stencil && params.count("iterations") ? std::stoll(params.at("iterations")) : 1;
    std::string reduce_op = params.count("op") ? params.at("op") : "sum";

    const Tensor* primary = nullptr;
    std::string primary_key;
    if (wl == "matmul" || wl == "gemm") {
        primary = &inputs.at("A"); primary_key = "A";
    } else if (wl == "conv2d" || wl == "convolution") {
        primary_key = inputs.count("input") ? "input" : "in";
        primary = &inputs.at(primary_key);
    } else if (is_stencil) {
        primary_key = inputs.count("input") ? "input" : "grid";
        primary = &inputs.at(primary_key);
    } else if (is_reduce) {
        primary_key = inputs.count("input") ? "input" : "x";
        primary = &inputs.at(primary_key);
    } else {
        primary_key = inputs.count("input") ? "input" : "x";
        primary = &inputs.at(primary_key);
    }

    int64_t total_units = primary->shape.empty() ? primary->size() : primary->shape[0];
    std::vector<ClusterNodeInfo> nodes = all_nodes;
    auto counts = compute_node_counts(dec, nodes, total_units);
    int active_nodes = 0;
    for (int64_t c : counts) if (c > 0) ++active_nodes;
    bool multi_pass_stencil = is_stencil && (active_nodes > 1);
    int64_t n_passes = multi_pass_stencil ? stencil_iters : 1;

    auto t_start = std::chrono::high_resolution_clock::now();
    Tensor cur_primary = is_stencil ? *primary : Tensor();
    double sum_compute_max = 0.0, sum_comm_max = 0.0, sum_vram = 0.0;
    std::map<std::string, double> node_lats;
    Tensor final_out;

    for (int64_t pass = 0; pass < n_passes; ++pass) {
        const Tensor& src_prim = is_stencil ? cur_primary : *primary;
        struct TaskSlice {
            size_t idx = 0;
            int64_t start = 0, end = 0;
            bool has_top = false, has_bot = false;
            std::vector<uint8_t> rpc_payload;
            TensorMap local_tensors;
            ParamMap local_params;
        };
        std::vector<TaskSlice> tasks;
        int64_t off = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            int64_t cnt = counts[i];
            int64_t srow = off, erow = off + cnt;
            off = erow;
            if (cnt <= 0) continue;

            TaskSlice ts;
            ts.idx = i;
            ts.start = srow;
            ts.end = erow;
            ts.has_top = is_stencil && (srow > 0);
            ts.has_bot = is_stencil && (erow < total_units);
            int64_t pstart = srow - (ts.has_top ? 1 : 0);
            int64_t pend = erow + (ts.has_bot ? 1 : 0);

            TensorMap n_tensors;
            for (const auto& [k, v] : inputs) {
                if (k == primary_key) n_tensors[k] = slice_dim0(src_prim, pstart, pend);
                else n_tensors[k] = v;
            }
            ts.local_params = params;
            int64_t local_iters = multi_pass_stencil ? 1 : stencil_iters;
            if (is_stencil) ts.local_params["iterations"] = std::to_string(local_iters);

            if (nodes[i].is_local) {
                ts.local_tensors = std::move(n_tensors);
            } else {
                Decision wd;
                wd.selected_gpus = {0};
                wd.work_distribution = {{"GPU0", 1.0}};
                wd.execution_mode = "single_device";
                wd.chunk_size = dec.chunk_size;
                wd.block_size = dec.block_size;
                wd.comm_path = dec.comm_path;
                std::ostringstream meta;
                meta << "{\"workload\": " << Json::escape(wl)
                     << ", \"decision\": " << decision_to_json(wd, true);
                if (is_stencil) meta << ", \"iterations\": " << local_iters;
                if (is_reduce) meta << ", \"op\": " << Json::escape(reduce_op);
                meta << "}";
                ts.rpc_payload = serialize_tensors(n_tensors, meta.str());
            }
            tasks.push_back(std::move(ts));
        }

        std::vector<Tensor> slice_outs(nodes.size());
        std::vector<double> slice_exec(nodes.size(), 0.0), slice_comm(nodes.size(), 0.0), slice_wall(nodes.size(), 0.0), slice_vram(nodes.size(), 0.0);
        std::vector<std::string> failed_names;
        std::mutex fail_mu;
        std::vector<std::thread> threads;
        threads.reserve(tasks.size());

        // Launch remote transfers first, then local (matches Python dispatcher)
        auto run_slice = [&](size_t ti) {
            const auto& ts = tasks[ti];
            const auto& nd = nodes[ts.idx];
            auto nt0 = std::chrono::high_resolution_clock::now();
            try {
                if (nd.is_local) {
                    Decision ldec = dec;
                    ldec.selected_gpus = {0};
                    ldec.work_distribution = {{"GPU0", 1.0}};
                    ldec.execution_mode = "single_device";
                    auto [lo, lm] = execute_local_workload(wl, ts.local_tensors, ts.local_params, ldec);
                    if (is_stencil && (ts.has_top || ts.has_bot)) {
                        int64_t lo_r = ts.has_top ? 1 : 0;
                        int64_t hi_r = lo.shape[0] - (ts.has_bot ? 1 : 0);
                        lo = slice_dim0(lo, lo_r, hi_r);
                    }
                    double dt = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - nt0).count();
                    slice_outs[ts.idx] = std::move(lo);
                    slice_exec[ts.idx] = lm.t_exec_ms;
                    slice_comm[ts.idx] = lm.t_comm_ms;
                    slice_wall[ts.idx] = dt;
                    slice_vram[ts.idx] = lm.peak_vram_mb;
                } else {
                    auto resp = dispatch_remote_bytes(nd, ts.rpc_payload);
                    auto [rtens, rmeta] = deserialize_tensors(resp);
                    Tensor ro = std::move(rtens["output"]);
                    if (is_stencil && (ts.has_top || ts.has_bot)) {
                        int64_t lo_r = ts.has_top ? 1 : 0;
                        int64_t hi_r = ro.shape[0] - (ts.has_bot ? 1 : 0);
                        ro = slice_dim0(ro, lo_r, hi_r);
                    }
                    double dt = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - nt0).count();
                    const auto& wm = rmeta.get("metrics");
                    slice_outs[ts.idx] = std::move(ro);
                    slice_exec[ts.idx] = wm.get("t_exec_ms").as_double(dt);
                    slice_comm[ts.idx] = std::max(0.0, dt - slice_exec[ts.idx]);
                    slice_wall[ts.idx] = dt;
                    slice_vram[ts.idx] = wm.get("peak_vram_mb").as_double(0.0);
                }
            } catch (const std::exception&) {
                std::lock_guard<std::mutex> lk(fail_mu);
                failed_names.push_back(nd.name);
            }
        };

        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            if (!nodes[tasks[ti].idx].is_local) threads.emplace_back(run_slice, ti);
        }
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            if (nodes[tasks[ti].idx].is_local) threads.emplace_back(run_slice, ti);
        }
        for (auto& th : threads) th.join();

        // Mid-flight automatic failover across surviving nodes
        if (!failed_names.empty()) {
            std::vector<ClusterNodeInfo> surviving;
            for (const auto& nd : nodes) {
                if (std::find(failed_names.begin(), failed_names.end(), nd.name) == failed_names.end()) {
                    surviving.push_back(nd);
                } else {
                    failed_accum.push_back(nd.name);
                }
            }
            if (surviving.empty() || failover_depth >= static_cast<int>(nodes.size())) {
                throw std::runtime_error("All cluster nodes failed during failover");
            }
            if (surviving.size() == 1 && surviving[0].is_local) {
                Decision ldec = dec;
                ldec.selected_gpus = {0};
                ldec.work_distribution = {{"GPU0", 1.0}};
                ldec.execution_mode = "single_device";
                ldec.comm_path = "none";
                auto [lo, lm] = execute_local_workload(wl, inputs, params, ldec);
                lm.failover_triggered = true;
                lm.failed_nodes = failed_accum;
                return {std::move(lo), std::move(lm)};
            }
            Decision redist = dec;
            redist.selected_gpus.clear();
            redist.work_distribution.clear();
            for (const auto& s : surviving) {
                redist.selected_gpus.push_back(s.node_id);
                redist.work_distribution["GPU" + std::to_string(s.node_id)] = 1.0 / static_cast<double>(surviving.size());
            }
            auto res = dispatch_cluster_workload(wl, inputs, params, redist, surviving, failover_depth + 1, failed_accum);
            res.second.failover_triggered = true;
            res.second.failed_nodes = failed_accum;
            return res;
        }

        double max_ex = 0.0, max_cm = 0.0, max_w = 0.0, min_w = 1e18;
        for (const auto& ts : tasks) {
            max_ex = std::max(max_ex, slice_exec[ts.idx]);
            max_cm = std::max(max_cm, slice_comm[ts.idx]);
            max_w = std::max(max_w, slice_wall[ts.idx]);
            min_w = std::min(min_w, slice_wall[ts.idx]);
            sum_vram += slice_vram[ts.idx];
            node_lats[nodes[ts.idx].name] += slice_wall[ts.idx];
        }
        sum_compute_max += max_ex;
        sum_comm_max += max_cm;

        if (is_reduce) {
            bool is_max = (reduce_op == "max" || reduce_op == "MAX");
            double agg = is_max ? -1e30 : 0.0;
            for (const auto& ts : tasks) {
                double v = slice_outs[ts.idx].scalar();
                agg = is_max ? std::max(agg, v) : (agg + v);
            }
            final_out = Tensor({1}, {static_cast<float>(agg)});
        } else {
            size_t tot_floats = 0;
            std::vector<int64_t> out_shp;
            int64_t total_dim0 = 0;
            for (const auto& ts : tasks) {
                const auto& so = slice_outs[ts.idx];
                tot_floats += so.data.size();
                if (out_shp.empty()) out_shp = so.shape;
                total_dim0 += so.shape.empty() ? so.size() : so.shape[0];
            }
            if (!out_shp.empty()) out_shp[0] = total_dim0;
            final_out = Tensor(out_shp, std::vector<float>{});
            final_out.data.reserve(tot_floats);
            for (const auto& ts : tasks) {
                const auto& so = slice_outs[ts.idx];
                final_out.data.insert(final_out.data.end(), so.data.begin(), so.data.end());
            }
            if (is_stencil && pass + 1 < n_passes) cur_primary = final_out;
        }
    }

    double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_start).count();
    double max_nl = 0.0, min_nl = 1e18;
    Metrics m;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (counts[i] > 0) {
            m.participating_nodes.push_back(nodes[i].name);
            double l = node_lats[nodes[i].name];
            max_nl = std::max(max_nl, l);
            min_nl = std::min(min_nl, l);
        }
    }
    m.wall_time_ms = wall_ms;
    m.t_exec_ms = sum_compute_max;
    m.t_comm_ms = std::max(0.0, wall_ms - sum_compute_max);
    m.t_idle_ms = (m.participating_nodes.size() > 1) ? std::max(0.0, max_nl - min_nl) : 0.0;
    m.peak_vram_mb = sum_vram / static_cast<double>(std::max<int64_t>(1, n_passes));
    m.hardware_mode = (m.participating_nodes.size() > 1 || (nodes.size() > 1 && counts[0] == 0))
                          ? "DISTRIBUTED_CLUSTER_" + std::to_string(m.participating_nodes.size()) + "_NODES"
                          : Runtime::instance().backend_name();
    m.node_latencies_ms = std::move(node_lats);
    m.decision = dec;
    m.failed_nodes = std::move(failed_accum);
    m.failover_triggered = !m.failed_nodes.empty();
    return {std::move(final_out), std::move(m)};
}

} // namespace detail

// -------------------- Public High-Level C++ API --------------------
inline void set_transport(const std::string& mode) {
    detail::transport_mode_ref() = mode;
}

inline std::pair<Tensor, Metrics> submit(
    const std::string& workload,
    const TensorMap& inputs,
    const ParamMap& params = {},
    const Decision* decision_override = nullptr
) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::string wl = workload;
    for (char& c : wl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    std::ostringstream req;
    req << "{\"action\": \"rl_decide\", \"workload\": " << detail::Json::escape(wl) << ", \"dims\": {";
    if (wl == "matmul" || wl == "gemm") {
        const auto& A = inputs.at("A");
        const auto& B = inputs.at("B");
        req << "\"M\": " << A.shape[0] << ", \"N\": " << B.shape[1] << ", \"K\": " << A.shape[1];
    } else if (wl == "conv2d" || wl == "convolution") {
        const auto& x = inputs.count("input") ? inputs.at("input") : inputs.at("in");
        const auto& f = inputs.count("filter") ? inputs.at("filter") : inputs.at("kernel");
        req << "\"N\": " << x.shape[0] << ", \"H\": " << x.shape[1] << ", \"W\": " << x.shape[2]
            << ", \"C\": " << x.shape[3] << ", \"R\": " << f.shape[0] << ", \"S\": " << f.shape[1]
            << ", \"K\": " << f.shape[3];
    } else if (wl == "stencil" || wl == "stencil2d") {
        const auto& g = inputs.count("input") ? inputs.at("input") : inputs.at("grid");
        std::string it = params.count("iterations") ? params.at("iterations") : "1";
        req << "\"H\": " << g.shape[0] << ", \"W\": " << g.shape[1] << ", \"steps\": " << it;
    } else if (wl == "reduce" || wl == "reduction") {
        const auto& x = inputs.count("input") ? inputs.at("input") : inputs.at("x");
        std::string op = params.count("op") ? params.at("op") : "sum";
        req << "\"N\": " << x.size() << "}, \"merge\": " << ((op == "max") ? "\"max\"" : "\"sum\"");
        goto skip_dims_close;
    } else {
        const auto& x = inputs.count("input") ? inputs.at("input") : inputs.at("x");
        const auto& w = inputs.count("weights") ? inputs.at("weights") : inputs.at("w");
        req << "\"B\": " << x.shape[0] << ", \"layers\": 1, \"hidden\": " << x.shape[1] << ", \"out_dim\": " << w.shape[1];
    }
    req << "}";
skip_dims_close:
    if (params.count("iterations")) req << ", \"iterations\": " << params.at("iterations");
    if (decision_override != nullptr && decision_override->has_override) {
        req << ", \"decision_override\": " << detail::decision_to_json(*decision_override);
    }
    req << "}";

    auto resp = detail::Runtime::instance().decision_rpc(req.str());
    if (!resp.get("ok").as_bool(false)) {
        throw std::runtime_error("Decision Service error: " + resp.get("error").as_str());
    }
    Decision dec = detail::parse_decision(resp.get("decision"), decision_override != nullptr);
    bool req_remote = resp.get("requires_remote").as_bool(false);

    if (!req_remote) {
        auto [out, m] = detail::execute_local_workload(wl, inputs, params, dec);
        m.wall_time_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0
        ).count();
        return {std::move(out), std::move(m)};
    }

    auto nodes = detail::parse_nodes(resp.get("nodes"));
    auto [out, m] = detail::dispatch_cluster_workload(wl, inputs, params, dec, nodes);
    m.wall_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0
    ).count();
    return {std::move(out), std::move(m)};
}

inline std::pair<Tensor, Metrics> submit_custom(
    const std::string& kernel_code,
    const TensorMap& inputs,
    const std::vector<int64_t>& output_shape,
    const Decision* decision_override = nullptr
) {
    auto t0 = std::chrono::high_resolution_clock::now();
    const auto& in_arr = inputs.begin()->second;
    int64_t total_elements = in_arr.size();

    std::ostringstream req;
    req << "{\"action\": \"compile_custom\", \"kernel_code\": " << detail::Json::escape(kernel_code)
        << ", \"N\": " << total_elements;
    if (decision_override != nullptr && decision_override->has_override) {
        req << ", \"decision_override\": " << detail::decision_to_json(*decision_override);
    }
    req << "}";

    auto resp = detail::Runtime::instance().decision_rpc(req.str());
    if (!resp.get("ok").as_bool(false)) {
        throw std::runtime_error("compile_custom failed: " + resp.get("error").as_str());
    }
    Decision dec = detail::parse_decision(resp.get("decision"), decision_override != nullptr);
    bool req_remote = resp.get("requires_remote").as_bool(false);
    std::string so_path = resp.get("so_path").as_str();
    std::string symbol = resp.get("symbol").as_str();

    if (!req_remote) {
        auto fn = detail::Runtime::instance().resolve_custom(so_path, symbol);
        Tensor out(output_shape, 0.0f);
        auto kt0 = std::chrono::high_resolution_clock::now();
        int rc = fn(in_arr.data.data(), out.data.data(), total_elements);
        if (rc != 0) throw std::runtime_error("Custom kernel execution failed rc=" + std::to_string(rc));
        double k_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - kt0).count();
        Metrics m;
        m.t_exec_ms = k_ms;
        m.wall_time_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        m.t_comm_ms = std::max(0.0, m.wall_time_ms - k_ms);
        m.hardware_mode = detail::Runtime::instance().backend_name();
        m.participating_nodes = {"gpuhive1"};
        m.decision = dec;
        return {std::move(out), std::move(m)};
    }

    auto nodes = detail::parse_nodes(resp.get("nodes"));
    auto counts = detail::compute_node_counts(dec, nodes, total_elements);
    Tensor out(output_shape, 0.0f);
    std::vector<double> slice_lat(nodes.size(), 0.0);
    std::vector<std::string> failed;
    std::mutex fail_mu;
    std::vector<std::thread> threads;

    int64_t off = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        int64_t cnt = counts[i];
        int64_t srow = off, erow = off + cnt;
        off = erow;
        if (cnt <= 0) continue;

        threads.emplace_back([&, i, srow, erow, cnt]() {
            auto st0 = std::chrono::high_resolution_clock::now();
            try {
                if (nodes[i].is_local) {
                    auto fn = detail::Runtime::instance().resolve_custom(so_path, symbol);
                    int rc = fn(in_arr.data.data() + srow, out.data.data() + srow, cnt);
                    if (rc != 0) throw std::runtime_error("Local custom kernel failed");
                } else {
                    TensorMap rmap;
                    rmap[inputs.begin()->first] = detail::slice_dim0(in_arr, srow, erow);
                    Decision wd;
                    wd.selected_gpus = {0};
                    wd.work_distribution = {{"GPU0", 1.0}};
                    wd.execution_mode = "single_device";
                    std::ostringstream meta;
                    meta << "{\"workload\": \"custom\", \"kernel_code\": " << detail::Json::escape(kernel_code)
                         << ", \"output_shape\": [" << cnt << "], \"decision\": " << detail::decision_to_json(wd, true) << "}";
                    auto pl = detail::serialize_tensors(rmap, meta.str());
                    auto rx = detail::dispatch_remote_bytes(nodes[i], pl);
                    auto [rtens, rmeta] = detail::deserialize_tensors(rx);
                    const auto& rout = rtens.at("output");
                    std::memcpy(out.data.data() + srow, rout.data.data(), static_cast<size_t>(cnt) * sizeof(float));
                }
                slice_lat[i] = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - st0).count();
            } catch (const std::exception&) {
                std::lock_guard<std::mutex> lk(fail_mu);
                failed.push_back(nodes[i].name);
            }
        });
    }
    for (auto& th : threads) th.join();

    if (!failed.empty()) {
        // Fallback across local or surviving nodes on failure
        auto fn = detail::Runtime::instance().resolve_custom(so_path, symbol);
        int rc = fn(in_arr.data.data(), out.data.data(), total_elements);
        if (rc != 0) throw std::runtime_error("Custom kernel failover failed");
    }

    Metrics m;
    double max_l = 0.0, min_l = 1e18;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (counts[i] > 0) {
            m.participating_nodes.push_back(nodes[i].name);
            m.node_latencies_ms[nodes[i].name] = slice_lat[i];
            max_l = std::max(max_l, slice_lat[i]);
            min_l = std::min(min_l, slice_lat[i]);
        }
    }
    m.wall_time_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    m.t_exec_ms = max_l;
    m.t_comm_ms = std::max(0.0, m.wall_time_ms - max_l);
    m.t_idle_ms = (m.participating_nodes.size() > 1) ? std::max(0.0, max_l - min_l) : 0.0;
    m.hardware_mode = (m.participating_nodes.size() > 1) ? "DISTRIBUTED_CLUSTER_" + std::to_string(m.participating_nodes.size()) + "_NODES" : detail::Runtime::instance().backend_name();
    m.decision = dec;
    m.failed_nodes = failed;
    m.failover_triggered = !failed.empty();
    return {std::move(out), std::move(m)};
}

} // namespace gph

#endif /* GPUHIVE_HPP */
