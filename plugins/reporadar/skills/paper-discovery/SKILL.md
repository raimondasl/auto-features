---
name: paper-discovery
description: >
  Find research papers a repository should ACT ON — techniques it could adopt — rather than
  papers about its topic. Use when the user asks what recent work applies to this project, what
  they should read or implement, whether a paper is relevant here, or asks to review the
  research landscape for the codebase they are in. Not for general literature search unattached
  to a repository.
---

# Paper discovery for this repository

RepoRadar answers a narrower question than literature search: **given this repository, which
papers could genuinely improve it?** That is a utility judgment, not a topical-relevance one,
and the correct answer is often *none* — an empty result is a real answer, not a failure.

It profiles the working tree, retrieves candidates, and gates them with an LLM actionability
judgment. On a 25-repository benchmark, judged by GPT-5.5, it scores mean net@2 **+4.20** with
Claude Haiku as the gate and dense discovery on, against **−8.12** for keyword ranking without the
gate.

## When to use this

Reach for these tools when the user asks:

- "what recent research applies to this project?"
- "is there work I should be building on here?"
- "should we implement anything from the literature?"
- "is this paper relevant to us?" (→ `explain_relevance`)
- "find me papers about X for this repo" (→ `search_papers`)

Do **not** use it for literature search unconnected to a repository — it conditions everything
on the working tree, and asked about a topic in the abstract it will answer about the wrong
thing.

## Tools

| tool | use |
|---|---|
| `get_repo_profile` | What RepoRadar thinks this project is. Check this first when results look wrong — a bad profile explains a bad digest. |
| `get_ranked_papers` | The digest: papers judged actionable for this repository, best first. Each carries `found_by`, the retrieval channel that contributed it. |
| `explain_relevance` | Why one specific arXiv paper was or was not surfaced, including `found_by`. |
| `search_papers` | Search the stored corpus by query, still conditioned on this repository. |
| `setup_repo` | Initialise RepoRadar here. Call it with no arguments first: it answers with the repository's profile and asks which arXiv categories to use. |
| `update_corpus` | Collect, rank and gate papers. Minutes, with progress — the only tool that fetches anything. Its `collected_in` says which environment the pipeline ran in. |
| `rate_paper` | Record the user's **1–5** usefulness rating. Anything outside 1–5 is rejected. A 3 is accepted and then *ignored* by the feedback loop, which learns only from 4–5 and 1–2 — so do not default to 3 when the user is vague, ask them. |

`get_ranked_papers` reads what has already been collected and never fetches on its own. If it
returns nothing, the store is probably empty rather than the literature — call `update_corpus`,
rather than reporting "no relevant papers exist".

## Setup — you do this, the user does not

**If a tool asks for `repo_path`, give it one.** The server refuses to act on a directory it
cannot identify as a project, rather than guessing — an editor launches a plugin's MCP server in
the plugin's own folder by default, and a digest built for the wrong repository is worse than no
digest because it still looks like an answer.

You will see:

```json
{"status": "needs_input", "missing": ["repo_path"], "repo_path": "<where it landed>", ...}
```

**You know where the project is** — you are working in it. Call `setup_repo` with the absolute
path, and the server remembers it for every later call in the session:

```
setup_repo(repo_path="/absolute/path/to/the/project")
```

Confirm with the user if you are unsure which project they mean. Every tool also reports
`repo_source`, which says how the directory was decided — `client root` (your editor told it),
`told by the caller` (you did), or `cwd (...)` with the reason it had to fall back.

**Do not send the user to a terminal.** Setup is two tool calls:

1. `setup_repo` with no arguments. It comes back `needs_input`, asking for `categories` and
   handing you this repository's inferred profile — keywords, libraries, domains.
2. Read that profile, propose arXiv categories that fit it, **confirm them with the user**, then
   call `setup_repo` again with `categories`.

Propose rather than ask blind: "this looks like a cryptography library, so `cs.CR` — does that
match?" is a question someone can answer. "Which arXiv categories do you want?" is not. Getting
this wrong is expensive: on the wrong field it is the difference between a digest and noise, and
it is the one setting no benchmark number justifies.

Then call `update_corpus`. It takes minutes and reports progress; say what it is doing rather
than going quiet. With dense discovery enabled it runs the pipeline in a separate `uvx`
environment that has the embedding model, which the first time means several extra minutes of
building it — narrate that, because silence there reads as a hang.

**Read its `warnings` before reporting the result.** They are separate from `progress` because
they change what the digest means: a stage that was configured and could not run — HyDE
unavailable, a source that failed — makes a thin result evidence about the *setup*, not about the
literature. Say which one it is. "Nothing came back, and dense discovery was not running" is a
useful sentence; "no relevant papers exist" in the same situation is wrong.

Any tool answering `{"status": "not_configured"}` means the repository has no config yet — start
at step 1. A tool answering `{"status": "needs_input"}` is asking you for something specific and
naming the call to retry; it is not an error, and reporting it as one strands the user.

## Three gaps that fail silently, and what each costs

None of these stops a run. Each one makes the digest worse without an error, so check for them
rather than read a thin result as the state of the literature.

- **No API key** — the actionability gate is skipped, and then nothing is recommended. A paper the
  gate has not judged lands in `maybe_relevant` at best, and `papers` comes back empty. That is not
  the system abstaining: no paper was judged. One key suffices, from Anthropic or OpenAI, and
  `setup_repo` configures the gate for the one it finds. With both, it uses Anthropic's. With
  neither it writes an OpenAI gate, so if the user will store an Anthropic key, pass
  `provider="claude"`. In a config that already exists, change `suggestions.provider` to `claude`.

  **This is the one thing you cannot do for the user, and you should not try.** Do not ask them
  to paste a key into the chat and do not accept one if they offer — anything said here is in
  the transcript. They run `rr auth` themselves, once; it prompts without echoing and stores the
  key where the server can read it. An exported `OPENAI_API_KEY` also works when the server can
  see it, which it often cannot, because an editor-launched server does not reliably inherit a
  shell environment.

  If `update_corpus` warns that the gate did not run, its warning gives the reason. A missing key is
  the usual one. A refused key or an account without credit is reported the same way, in the
  vendor's own words. Tell the user what it costs: until it is fixed, no paper is a recommendation.

  **Azure OpenAI needs no key at all.** If the user has Azure OpenAI, the user signs in with
  `az login` themselves, and you call `setup_repo` with `provider="azure_openai"`,
  `azure_endpoint` and `azure_deployment`, plus optionally `azure_finescale_deployment` (a
  deployment that returns logprobs) and `azure_tenant`. Ask the user for these; they are not
  secrets, and no reading of the repository can supply them.

  - **The endpoint** is the Endpoint the Azure portal shows on the resource's page. Ask for it
    as it is: `https://<resource>.openai.azure.com`, `….cognitiveservices.azure.com` and
    `….services.ai.azure.com` all work, and the portal often shows the second.
  - **The deployment** is the name chosen in Azure, **not the model name**. The two often match,
    but a deployment called `gpt-4o` can run any model.

  The **Cognitive Services OpenAI User** role is a diagnosis, not a setup step. If calls fail
  with 403, the user's account lacks it on the resource — Owner or Contributor alone are refused
  — and only they or an administrator can grant it. When collection has worked, the role is
  there; do not tell the user they still need it. On Azure the fine-scale rescore runs
  uncalibrated; say so if it comes up.
- **No dense index** — the one step that is still a command, because 1.1 GB does not belong
  inside a tool call. It was worth **+1.36 net@2**, measured with the fine-scale rescore on, and it
  is the *only* retrieval channel for 15 of 48 benchmark targets, including every repository with no
  arXiv bibliography. The `sync-index` skill has the command and the full cost; reach for it when
  `update_corpus` reports HyDE unavailable.

  It is a one-time act, not a prerequisite to repeat: once the index is synced, `update_corpus`
  searches it on its own, running the pipeline in a `uvx` environment that has the embedding
  model. Expect that first collection to take several minutes longer while the environment is
  built, and say so rather than letting it look like a hang.
- **Default `arxiv.categories`** — `cs.LG, cs.CL` is a guess that fits an ML repository and no
  other, which is why `setup_repo` refuses to write a config without being told.

`rr doctor` remains the fullest diagnosis and is worth suggesting when results look thin, but it
is a CLI command and the user may not have `rr` installed — the plugin does not provide it. Reach
for it only when the tools themselves have not explained the problem.

## Reporting results honestly

**An empty digest is a legitimate answer.** The system is built to abstain, three benchmark
repositories are negative controls where the correct output is nothing, and the metric gives
abstention a defined value. Do not pad a thin result to seem useful.

**Do not restate the paper's abstract as a recommendation.** The useful thing is what the
repository would *do* with it. `explain_relevance` gives the reasoning behind a pick; prefer it
over your own guess at why a paper was surfaced.

**Say which channel found a pick when it matters.** Every paper carries `found_by`:
`dense_discovery`, `arxiv_keywords`, `s2_recommendations`, a source such as `openalex` or
`dblp`, or `unrecorded` for papers collected before sources were recorded. Each channel only
adds papers no earlier one had, so `dense_discovery` means keyword search did **not** find it.
When the user asks whether dense discovery was worth it, or picks exist that keyword search
alone would have missed, say so with this rather than guessing. Do not read it as a quality
signal: the gate judged every paper the same way, whichever channel brought it in.

**Coverage is arXiv's.** For repositories whose literature lives elsewhere — cryptography,
databases, most of applied science — near-abstention is the best this can structurally do, and
that is a property of the source rather than of the project. Say so plainly rather than
presenting a weak digest as the state of the field.

**The judgments are one model's opinion under a rubric.** They are not ground truth. The benchmark
was scored by other models than the gate. Its two main judges, GPT-5.5 and Claude Sonnet 5, agree on
ranking and differ on strictness. Both scored papers that a repository went on to adopt well above
matched controls, and above papers that *other* repositories adopted. That is evidence about those
two judges, not about the gate that chose this digest.
