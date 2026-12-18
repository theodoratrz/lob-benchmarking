# FI-2010 sample (for tests only)

These eight gzipped text files are a small excerpt of the FI-2010 benchmark
dataset, used by the smoke and determinism tests and by CI. They are not
enough to train or compare models meaningfully.

**Source.** Ntakaris, A., Magris, M., Kanniainen, J., Gabbouj, M. and
Iosifidis, A. *Benchmark Dataset for Mid-Price Forecasting of Limit Order
Book Data with Machine Learning Methods.* Fairdata (IDA), 2017.
urn:nbn:fi:csc-kata20170601153214969115,
https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649
Rights holder: BigDataFinance.

**Licence.** Creative Commons Attribution 4.0 International (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/

**Changes made.** From `BenchmarkDatasets.zip` (sha256
`cea93692a270724fa91e8f124da641db727d757e5e0f0bb85067709e9932f664`),
folders `NoAuction/1.NoAuction_Zscore` and `NoAuction/3.NoAuction_DecPre`,
files `Train_Dst_NoAuction_{ZScore,DecPre}_CF_7.txt` and
`Test_Dst_NoAuction_{ZScore,DecPre}_CF_{7,8,9}.txt`: kept all 149 rows and,
for each of the five stocks in a file, only its first 300 snapshots (training
file) or first 100 snapshots (each test file), the same snapshots in both
versions (stocks located in the DecPre file); values are unchanged and
written in the original number format; files are gzipped. Produced by
`scripts/make_sample.py`; `tests/test_fi2010.py` checks the values against
the full files.
