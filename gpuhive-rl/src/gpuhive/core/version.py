"""Version of the package and, separately, of the wire contract."""

__version__ = "0.1.0"

#: Bumped whenever :class:`gpuhive.core.contract.DecisionParams` gains, loses or
#: changes the meaning of a field.  Cached binaries and serialised policies
#: record the contract version they were produced under, and are rejected on
#: mismatch rather than reinterpreted.
CONTRACT_VERSION = "1.0"
