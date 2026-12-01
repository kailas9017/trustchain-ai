# Demo video script (target 3:00)

Record the screen with the live app open. Speak slowly. Each block is roughly the time shown.

## 0:00-0:20 · The problem
> "AI systems give a verdict but can't tell you how far to trust it. When evidence conflicts,
> most models silently average it. TrustChain AI audits every decision it makes, and learns
> from outcomes which sources to trust."

Show: app title and the four tabs.

## 0:20-0:45 · A clean decision
Select **Clean application**.
> "All three sources agree. P(default) is low, evidence quality 100%, so it approves.
> Every reasoning step links to the evidence it used."

Scroll to the evidence graph: boxes are source documents, dots are facts.

## 0:45-1:30 · Conflicting evidence (main moment)
Select **Inflated income on the form**. Turn the **learned trust** toggle **off**.
> "Day one: every source is trusted equally. The form says a higher income than the bank
> statement. The system averages them and approves."

Turn the toggle **on**.
> "After seeing outcomes, it has learned that the bank statement is more reliable for income,
> and that overstating income is itself a risk sign: see the red arrow under P(default).
> Now the same application goes to human review, and this applicant really did default."

Point to: the red conflict edge in the graph, the "if we trusted each source alone" line,
evidence quality, and the policy checks table.

Click **Reveal outcome & run feedback**: show the error attribution and trust update.

## 1:30-2:00 · Stale and missing evidence
Select **Stale credit bureau report**, then **Everything wrong at once**.
> "An old bureau report is flagged and down-weighted. When the bank statement is missing,
> income can't be verified and confidence drops. Hard policy rules are applied and recorded."

## 2:00-2:35 · The feedback loop
Open the **Feedback loop** tab.
> "Nobody told the system which source lies. From 1,200 outcomes it learned the form overstates
> income and old bureau reports miss loans. On conflicting cases it approved 38% fewer bad loans,
> calibration error fell 60%, and approvals that secretly broke policy went from 6 to 1."

Show: trust curves, the warning-sign chart, the static vs learning table.

> "Is it luck? Five fresh datasets: fewer bad loans in all five. And on real German Credit
> outcomes, calibration still improves, but where the data can't tell the sources apart,
> the engine says so instead of pretending."

Show: the two robustness tables and the blue "honest finding" box.

## 2:35-2:55 · Audit trail
Open **Audit log**, tick **Only wrong decisions**, open one trace.
> "Every decision is stored as a machine-readable trace: evidence, provenance, conflicts,
> uncertainty, policy checks, the decision and the outcome, with the source to blame."

## 2:55-3:00 · Close
> "TrustChain AI: decisions you can audit, and confidence that learns."
