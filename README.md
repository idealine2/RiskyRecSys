# RiskyRecSys

_Codebase for the MSc thesis: 'Risky RecSys: Investigating the role of recommendation algorithms in the surfacing of potentially harmful videos in short-form video recommender systems'_

Short-form videos (SFV) have emerged as a dominant form of online media, popular among younger audiences.
The platforms serving them rely on recommender systems (RSs) to decide what content users see, raising concerns that their recommender algorithms (RAs) amplify potentially harmful content, particularly for youth users.
Existing risk assessments of SFV platforms mostly take the form of algorithmic audits, which treat the RA as a black box, are hard to reproduce, and often assign a single type of harm per video.
In this thesis, we investigate the role of the RA in surfacing potentially harmful content in SFV recommendations through an offline risk assessment.
Based on the literature, we identify common digital harms associated with SFV consumption and build a machine-learning pipeline that estimates a multidimensional risk profile for each video, covering five dimensions: hate speech, sexual content, violence, self-harm, and misinformation.
Using the MicroLens dataset, we compare five open-source RAs and a popularity baseline, relating the risk in their recommendations to users' prior interactions, the item catalogue and recommender performance.
We find that risk presence in recommendations largely follows that of users' prior interactions and global trends in the data, while the choice of personalised RA matters comparatively little.
Large shifts in risk occur for only a small share of users, which average measures obscure.
We find no meaningful correlation between risk presence and recommender performance. 
These findings suggest that RAs are not the primary driver of risk propagation, and they point to opportunities for harm mitigation through re-ranking, filtering, catalogue moderation and greater user control over inferred interests.

## Overall pipeline of project

![Pipeline](graphics/pipeline.png)

## Structure of the project

The codebase for this project is divided in two main components: risk profile creation and the RS experiments.
The risk profile creation parts include the code used for preprocessing, 
Where it was used, we also include the instructions for creating containers to run on external GPUs.

The [README in risk-profiles](risk-profiles/README.md)  contains instructions on running the risk detection models.
The [README in recommender-experiment](recommender-experiment/README.md) contains instructions on running the RS experiment and analysing results.

```text
my-project/
    data/
        MicroLens-100k/
            data-splits/
            MicroLens-100k_pairs.csv
            MicroLens-100k_pairs.tsv
    graphics/
    recommender-experiment/
        configs/
        results/
        rp_output/
        src/
        pyproject.toml
        ...
    risk-profiles/
        preprocessing/
        mfsvfnd/
        more/
        mtikguard/
        ...
    ...
```

## Hardware used in this project

Most experiments and all analysis was run on a MacBook Pro 2024 (M4 Pro).
When not run locally, we used the TU Delft's DAIC [1].


## References

[1] The DAIC team, ‘The Delft AI Cluster (DAIC)’, 2015, Delft University of Technology. doi: 10.4233/RRID:SCR_025091.
