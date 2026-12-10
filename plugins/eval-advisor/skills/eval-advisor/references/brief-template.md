# Brief template

The brief is the one file the advisor writes. It is plain Markdown for people. It also lets a
later session (the advisor in resume mode, or the eval-builder) pick up where this one stopped.

Default path: `evals/eval-brief.md` when the working directory looks like a repository (a `.git`
folder, or a dependency manifest such as `pyproject.toml`, `package.json` or `requirements.txt`).
Otherwise `./eval-brief.md` in the current directory. Say the path to the user, write the file,
and then give the hand-off (SKILL.md Step 7) in the same message. Do not wait for a confirmation that the file may be written; offer to move it
afterwards.

Rules for filling it:

- Use only what the user told you or what you read in files they pointed to or that you found
  read-only in their repo. Do not invent details.
- Label every failure mode `hypothesis` (from conversation or from reading code) or `observed`
  (the user saw it in real traces and has notes or labels to show). Interview-only failure modes
  are always `hypothesis`.
- Do not put pass-rate targets or thresholds in the file. They come after a baseline run on real
  data.
- Do not paste secrets, credentials or customer records into the file. Refer to their location.
- "Prepared by" is optional; leave it out unless the user wants it.

## Template

```markdown
# Evaluation brief: <use case name>

Date: <YYYY-MM-DD>
Prepared by: <optional>
Brief status: <draft | resumed and updated on YYYY-MM-DD>
Error analysis status: <not started | in progress | done on YYYY-MM-DD>
Where the traces and notes are: <path or "none yet">

## 1. What this is and the decision it supports
<Two to four plain sentences: what the application does, who uses it, and the decision this
evaluation work should help make (ship, choose between options, prove it is ready, catch drift).>

## 2. What I found in the repo and what the user told me
- System shape: <single prompt | retrieval | tools or agent | multi-turn | document processing | coding | voice | multi-agent>
- Traces or logs: <where, what format, roughly how many, or none>
- Existing evals or judges: <paths and one line on what each checks, or none>
- Who decides what a good answer is: <name or role; the product owner or equivalent>
- Consequence if wrong: <what can it spend, change, or advise; can it be undone>
- Code observations: <things noticed in the code to verify, not failure modes>
- Traces are: <real | synthetic | mixed>; owner asked: <yes | not yet>

## 3. Recommended next steps, in order
Step 1 comes first and the rest depend on it. Anything marked provisional may change once step
1 is done.

1. **Look at the traces (error analysis).** <How to get or create the traces, how many, who
   reads them, how to label them, where to put the notes. Status: not started | in progress | done.>
2. <Next step. Provisional until step 1 is done.>
3. ...

## 4. Failure modes
| # | Failure mode (specific) | Evidence | Where it came from | Likely check |
|---|---|---|---|---|
| F1 | <what goes wrong> | hypothesis \| observed (n of N traces read) | <conversation, code, trace ids> | code check \| judge \| human review |

Hypotheses are guesses to look for in the traces. They are not findings.
Also list problems that are not the model's fault, and anything dropped as not a failure.

## 5. Datasets and labels
- Discovery pool: <about 100 diverse traces; how they will be sampled or created>
- Code checks: <a few Pass and Fail examples for each rule>
- Judges: <100 to 200 labeled examples for each failure mode, split into train, dev and test>
- Regression set: <grows from confirmed failures>

## 6. Workshop modules to use
- <module path from the live workshop> because <failure mode or signal>
Skip for now:
- <module> because <reason>

## 7. Optional learning
- <topic for the tutor ("Teach me about ...")>, only if the user wants to learn it first.

## 8. Open questions and assumptions
- <item>

## 9. How to continue
- Build the evals: start the eval-builder in this repository and tell it to read this file first.
- Come back to the advisor after error analysis: it reads this file and picks up at step 1.
```
