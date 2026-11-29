---
name: literature-verification
description: >-
  Use when reviewing papers, adding citations, comparing methods, or making
  priority or novelty statements. Requires direct source access, records access
  metadata, distinguishes verified content from unverified claims, and forbids
  reconstruction from memory.
metadata:
  author: NeuralExtrapolate
  version: "0.1.0"
  scope: project
user-invocable: true
---

# Literature Verification

## When to use

Use for every literature review, citation addition, related-work section,
priority claim, novelty claim, or comparison with a named paper.

## Required evidence

For each source, record:

- full title, authors, venue, year;
- arXiv identifier, DOI, or canonical proceedings URL;
- the exact file or page actually read;
- access date and verifier;
- verification status: verified-full, verified-abstract, or unverified.

Never infer a paper's contents from its title, abstract alone when a stronger
claim is made, or another paper's description of it.

## Procedure

1. Locate the canonical record. Prefer the proceedings version and the arXiv
   record. Check that the title and authors match the request.
2. Access the abstract and, for any claim about method, theorem, experiment, or
   limitation, access the relevant full-text section.
3. Record a short paraphrase and, when useful, a page or section reference. Do
   not copy long passages.
4. Decide the status. If the source cannot be accessed, mark it unverified and
   say exactly what is unknown.
5. Classify each statement as:
   - established finding reported by the source;
   - author's interpretation or claim;
   - our proposed hypothesis;
   - unverified assumption;
   - research gap.
6. Compare the source against NeuralExtrapolate only on dimensions the source
   actually addresses: task, architecture, training distribution, OOD axis,
   metrics, assumptions, and limitations.
7. Do not claim novelty. A novelty claim requires a documented search, a human
   review, and a precise statement of the closest prior work.

## Outputs

A verification table and prose with:

- canonical links;
- access dates;
- verified versus unverified status;
- claim classification;
- what the source does not establish;
- overlap and disagreement with the project.

## Stop conditions

Stop and report unverified if:

- only a search snippet or secondary summary is available for a load-bearing
  claim;
- the venue, year, or authors do not match;
- a theorem is cited without its assumptions;
- a paper is described as proving something the accessed text does not state.

Never fabricate a bibliography entry or a quotation.
