# 1,000 training days, checked with 2,000

Status: applied on 2026-12-26
Date: 2026-12-24
Resolves: question 3 of the journal entry of 23 December 2026 on the foundations; needed by V15c

The main results use the splits already in `splits.py`: 1,000 days before the first forecast, with a refit every 66 days. The same comparison is repeated with 2,000 days as a robustness check.

Reason: the LSTM did better with more history in a scratch run, so the check matters. The main sample has 3,643 days, and starting at 2,500 would leave too few forecast days for the tests at 22 days.

Both are fixed now, before any result on real prices. Report both whatever they show, and never swap which one is the main result. When the two are compared with each other, use only the forecast days they share.

To apply it: add the 2,000-day splits to `splits.py` and the second run to V15c.
