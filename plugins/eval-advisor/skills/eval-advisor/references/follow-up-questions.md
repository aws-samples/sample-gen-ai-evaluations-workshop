# Follow-up questions by workload

Ask these only after the user has said what they built and you know the system's shape. They
are open prompts for learning how the system works and where it hurts. Ask two to four at a
time, one batch per turn. They are not an exam: never turn them into yes/no checklist items,
and never tell the user what the "right" answer is.

Use the workshop module's own README (Key Concepts and Best Practices) to decide what to
recommend afterwards. That text is the source of truth and changes; this file only helps you
start the conversation.

## Any workload

- How do you check an answer today, if at all?
- Who decides whether an answer is acceptable, and what do they look at when deciding?
- What have you seen go wrong so far, even once?
- If one wrong answer reached a real user, what is the worst thing that would happen, and
  could it be undone?
- Where do your inputs and outputs live (logs, a database, a tracing tool, files)?

## Retrieval (RAG)

- When an answer is wrong, how do you tell whether the right document was never found or was
  found and misused?
- How do documents get split and indexed, and have any been added or changed recently?
- What does the system do when the answer is not in the documents?

## Agents and tool calling

- Which tools can it call, and which of them change something (send, pay, book, delete)?
- When a tool returns an error or an empty result, what does the agent say to the user?
- What does a successful task look like from the user's side, start to finish?
- Where in a long run do things usually go off track?

## Multi-turn chat

- Roughly how long are conversations, and where do they tend to go wrong (early, late, after a
  correction)?
- Does it need to remember things the user said earlier? What happens when it forgets?
- How does a conversation end: resolved, handed to a person, abandoned?

## Document processing and extraction

- Which fields matter most, and what does a wrong value cost?
- What do your messiest documents look like compared with the typical one?
- Who corrects the output today, and how often?

## Coding assistants and code review

- What counts as a good result here: tests pass, a reviewer agrees, a known issue is found?
- Is there a history (merged fixes, review comments) that could serve as the known-good answer?
- What does a bad result look like: wrong fix, noisy review, a patch that changes too much?

## Safety, guardrails and adversarial use

- What must the system never do or say, and who decided that?
- Who can reach it (employees, customers, the public), and what could someone try?
- What already blocks bad behavior (filters, policies, human review), and how do you know it
  works?

## Voice

- Where do you hear problems: recognition, wording, timing, tone?
- How do you listen back to real calls today?

## Several agents

- What does each agent own, and what information is shared between them?
- When two agents disagree or one drops information, who notices?

## Financial services and insurance

- Which actions touch money, accounts or customer records, and who must authorise them?
- When should the system hand a case to a person, and how do you check that it does?
- Which rules or policies is the system required to follow, and where are they written down?

## High volume and capacity

- What request volume and limits are you hitting, and what happens when you hit them?
- Have you looked at what fails today on your current model before comparing alternatives?
