"""Weight repair: a Weight Lab fault is put into a trained echo encoder, and a reader finds and repairs it from the
weights alone (configs/repair.yaml).

    cases      the configured cases and where each case's files live (the only module that knows the layout)
    weightlab  clean weights, faults and scores, through Weight Lab's own code (runs in Weight Lab's env)
    session    one reader on one case: investigation with code, then one repair, run once in the sandbox
    judge      recovered and located scores from the answer key, the sessions and the scores
"""
