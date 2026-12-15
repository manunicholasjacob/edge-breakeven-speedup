Answers TC R3-M3 (floor-insensitivity not robust; P0* has no intervals or between-session distribution) and the floor-variation part of R2-3.
Measures: 16 sessions, each a fresh process with a fresh PMIC sampler, preconditioned 'rest' or 'load' (8 each, seed 3400), cooled to 52 C, then a 30 s idle floor at 2400 MHz pinned and one under ondemand (order seeded), then ResNet-18 and GoogLeNet at 1 and 4 threads, giving each session's floor and its own P0* = (S4*P1 - P4)/(S4 - 1).
Expected: about 55 min. MAX_MIN 85. Writes results/floor_sessions.jsonl (floor windows, cells, one session_summary per session), meta.json (model sha256/bytes, the full session plan), snapshots.txt, summary.txt.
Feeds: Sec. IV "Which floor" (R11) and floor drift (R9), slots 2, 14 and 22 (decision D4), Tables tab:idle and tab:pstar, Sec. X Statistics (R53).
Limit: all 16 sessions fall within one boot on one day with room temperature uncontrolled, so this is a within-day distribution, not a distribution across days or boards.

Job 36 (added 4 Dec 2026): identical to job 34 but run after one clean reboot, so the floor distribution covers a second boot. results/boot_info.txt records the boot time and boot_id.
