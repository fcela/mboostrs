# Deviations from PROTOCOL.md

1. Yolanda (OpenML 42705) is not in the run. Its first download failed the
   md5 checksum, so `prep.py` dropped it as the protocol specifies. A second
   download was attempted before any model was run; it had fetched 80 MB in
   54 minutes and stalled, and was stopped. The run has 55 tables: 22
   regression and 33 binary.
