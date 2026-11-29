Round 3. Approved: use the historical float32 rounding order for every law, and keep the 1e-12 gate.
- For each replica, form the point in the base frame, round it to float32 as the archived code did, then rotate.
- For Ring8 this reproduces the archived banks exactly (maximum difference 0), so the gate holds as specified.
- Record the exact order of operations in `execution.md`.

Standing rule for the rest of this task, so you do not have to stop again for this kind of issue:
- **Handle and record:** an issue that only concerns numerical representation (dtype, rounding order, operation order or file layout), where your fix reproduces the archived Ring8 bytes or values exactly. Write it down in `execution.md` and continue.
- **Stop and ask:** anything that would change what the protocol measures, which models or laws it uses, or how results are judged.

Next steps:
1. Profile one run.
2. Apply the 48-hour fallback if the projection needs it.
3. Start the 20-run queue on Mac mini.
4. Carry out the evaluations.

End with the usual report once every run and evaluation is complete. If something fails partway, report it with what finished.
