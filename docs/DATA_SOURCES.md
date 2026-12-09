# Data Sources

## DS-02 NASA C-MAPSS (Turbofan Engine Degradation Simulation)

- Publisher: NASA Prognostics Center of Excellence (PCoE)
- Official archive URL: https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip
- Official repository: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- Retrieved locally: archive present at data/raw/extracted/6. Turbofan Engine Degradation Simulation Data Set/CMAPSSData.zip
- Archive SHA-256: 74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f
- Format: whitespace-delimited text, no header row
- FD002 extracted files:
  - data/raw/fd002/train_FD002.txt (SHA-256: dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f, 53759 rows, 26 cols)
  - data/raw/fd002/test_FD002.txt (SHA-256: de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02, 33991 rows, 26 cols)
  - data/raw/fd002/RUL_FD002.txt (SHA-256: c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b, 259 rows, 1 col)
- Licensing/terms: not verified from included README in this audit; review before redistribution.
- Known limitations: simulated data, not real airline records; FD002 has 6 operating conditions.
