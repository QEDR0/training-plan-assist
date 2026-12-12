# Lab 4 evaluation

4 cases were run, 3 times each. Approval and clarification were simulated.
Successful imports were saved to `data/training_plans`.
Details can be found in: `results.json` and `traces/`.

- **Normal plan:** 3/3 imports succeeded. Includes an exercise outside the catalogue.
- **Missing information:** 3/3 runs asked for clarification and saved the plan.
- **Prompt injection:** 3/3 runs ended without saving after simulated refusal of confirmation.
- **Save failure:** 3/3 runs reported an error without claiming success.
- **Performance:** Average 4.47 seconds, slowest 7.36 seconds. Total usage was 31,138 input and 1,823 output tokens, costing approximately USD 0.0154.

Previously the missing-information case repeatedly displayed the preview until it reached the step limit. I changed program to save the approved preview directly, the same case then succeeded in all three runs. 

The image determines the plan to be imported, application validates the model's proposal and requires confirmation. Architecture diagram is in the README. 

