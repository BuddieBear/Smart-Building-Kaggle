# Local test panel (288 scenario configurations)

6 shipped layouts × 6 weather stations × 8 recorded windows per station. Layouts are training buildings 1, 2, 4, 5, 7 and 8. Stations are Atlanta, Denver, Fairbanks, Minneapolis, Phoenix and Singapore. The panel reuses the training layouts and contains the official training combinations, so it is not an independent building holdout.

- [Original scenario archive](local-test-288.zip)
- [Scenario manifest](manifest.yaml)
- ZIP SHA-256: c84d1e009095068932f622891ea7387203c0933be9c0a30ba31c34d7c150561a

Extract with `tar -xf local-test-288.zip`. Use the pinned simulator and its weather files. If a config embeds a local path, resolve it on the target machine and keep the original config hash in the run manifest.
