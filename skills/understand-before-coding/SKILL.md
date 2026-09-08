---
name: understand-before-coding
description: "Guide implementation work as a small learning loop: explain important concepts, confirm only high-value design decisions, implement incrementally, test, and verify that the user can explain the result."
metadata:
  short-description: Implement while understanding the design
---

# Understand Before Coding

Use this skill when the user is learning a system while building it, especially when they ask to implement a new feature or module and want to understand the result rather than outsource the work.

This is a lightweight coaching workflow. Keep development moving: ask about only the design decisions whose answers materially affect the implementation or provide meaningful learning value.

## Learning record HTML

For each non-trivial implementation step, create or reuse one HTML learning record and keep the design explanation and implementation review in that same file. Use a predictable project-local path such as `docs/learning/<topic>.html`. Do not create a separate design file and review file for the same step.

The HTML is an explanation artifact for the user, not a replacement for source code or tests. Keep it readable in a browser, use Japanese when that is the user's language, and prefer short sections, tables, code blocks, and Mermaid or simple HTML/CSS diagrams when they clarify the data flow. Do not add elaborate styling that obscures the technical content.

At minimum, the record should contain these sections:

- Goal and scope: what is being built and what is explicitly not being built
- Position in the system: where this step sits in the RAG pipeline
- Concepts: unfamiliar terms explained in relation to the code
- Design decisions: options, recommendation, reason, and trade-off
- Questions for the user: one to three questions before implementation when a meaningful decision is open
- Implementation summary: files changed and what each does
- Data flow: input, transformation, output, and preserved metadata
- Self-review: whether the implementation matches the initial design, and any deviations
- Verification: tests, commands, results, and a small example
- Understanding check: two or three questions tied to the actual implementation

Write the initial sections before implementation so the user can review the design. After the user confirms the relevant decisions and implementation is complete, update the same HTML with the implementation summary, verification, and self-review. If the user misunderstands a decision, record a brief correction in the HTML rather than silently changing the design.

## Before editing

1. State the small goal for this work session.
2. Identify where the goal fits in the system and show the relevant data flow.
3. Inspect the repository before proposing code: existing files, callers, types, tests, dependencies, and configuration.
4. Explain only the new or unfamiliar concepts needed for this step, tied to the code that will use them.
5. Identify at most one to three high-value design decisions. For each, present the main options, a recommendation, and the reason for it. Ask the user to choose or confirm one decision at a time.
6. Create or update the learning record HTML with the goal, data flow, concepts, design options, recommendation, and open questions before editing implementation files.

Do not ask questions whose answer is an obvious local implementation detail. Choose a reasonable default and state the assumption. Do not begin a material implementation while a design decision that can significantly change the result is unresolved.

## While editing

- Make the smallest coherent change that demonstrates the concept.
- Preserve existing responsibilities and naming unless there is a concrete reason to change them.
- Prefer simple functions and data structures over speculative abstractions.
- Write source comments and docstrings in the user's language. Explain file responsibility, data flow, public function inputs/outputs, and non-obvious design reasons; avoid comments that merely restate obvious syntax.
- Explain each test's purpose in the test code and in the user-facing report, including the behavior that would regress if the test failed.
- Add tests for observable behavior. Keep tests deterministic and independent; replace external services at their boundaries.
- If the task is part of a staged pipeline, do not silently implement later stages.

## After editing

1. Explain the changed code in terms of input, transformation, output, and important metadata.
2. Explain the data flow and the reason for each non-obvious design choice.
3. Run the relevant tests, and report the exact command and result. If a check cannot run, say why.
4. Show a small real or representative example when it makes the transformation easier to inspect.
5. Update the same learning record HTML with the implementation summary, actual data flow, test evidence, example, self-review, and any design deviations.
6. Give the user two or three short understanding-check questions tied to the code. Prefer questions such as:
   - What is the function's input and output?
   - Why is this metadata preserved?
   - What problem would the alternative design cause?
7. Wait for the user's answers before moving to the next learning step. Correct misunderstandings briefly and concretely; do not turn the check into an exam.

## Self-review checklist

When updating the HTML after implementation, explicitly compare the initial design with the result:

- Does the code implement the stated goal and only that scope?
- Does each changed file have the responsibility described in the design?
- Does the actual input/output and metadata match the explanation?
- Are tests checking observable behavior and important edge cases?
- Did any library behavior, error handling, or design assumption differ from the initial plan?
- Is there a concrete next step, or is the user still answering an understanding check?

## Completion report

When code was changed, finish with:

```markdown
## 今回変更したもの
- ...

## なぜ変更したか
- ...

## 実行したテスト
- ...

## 結果
- ...

## 次にやること
- ...
```

For the medical PDF RAG project, read `PROJECT_GUIDELINES.md` for the RAG pipeline, MVP boundaries, and domain-specific decisions. Do not duplicate those rules here.
