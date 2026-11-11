# Kickoff prompt (paste this as the first message to the agent)

You are taking over the CLIM-DL repository on branch `Clim_Agent`. Read `AGENTS.md`, then
`docs/agent/MISSION.md` (Step 0 and Step 1), `docs/agent/CODE_AUDIT.md` and `docs/agent/PHYSICS.md`.

Environment:
- `CLIM_DATA_DIR= E:\Boris_CLIM\training_data`  ← all datasets/checkpoints go here
- GPU: <NVidia RTX 4060, 8>   Disk quota: 200<GB>   Max wall-clock per training run: 4 <hours>
- Experimental validation data: "not yet", classical CLIM outputs: "not yet"
- Answers to open questions Q1–Q7: 
Q1: Typical movies are 250x250 or 500x500 pixels, 10-50ms exposure, 30-100 fps, 100-5000 frames per movies, validation is on EMCCD but we now work on sCMOS. In ideal case the model should be agnostic of these parameters wherever possible. NA is typically 0.6-1.4.
Q2: We are not at the training step yet, for the data I would say 200Gb maximum since we use dimension reduction in the architecture. For training I think we should start with 1h-2h max for testing and potentially then increase the amount of data,epoch, and size of the model to improve results if the results are promising
Q3: you dont have to worry about validation data yet, I will run the validation data on the models you develop myself so I will manage that part. Format will be .tif
Q4: I think non-fluctuating grain may be a separate class from the background if possible, labelled as background is also fine
Q5: Partially correlated neighbour maybe a single domain if their central pixel are still correlated to 0.5
Q6: Super-resolution factor, let's start at 4, this is a new direction we can always try to push it later
Q7: I think there is a default model in the repo but if absolutely needed we can check later





Do Step 0, then Step 1. Smoke-test before any long job. When Step 1 is complete, produce the
Gate 1 report with the `clim-gate-report` skill, don't commit it, and **stop and wait for my approval**. I will approve the commit and Do not begin Step 2 until I explicitly say "go to Step 2". Same is valid for all steps

