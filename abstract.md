# Abstract

**Learning guides evolution: the Baldwin effect in a grid world**
Tel Duke & Cameron Goit

The Baldwin effect is the idea that lifetime learning can shape evolution even though learned knowledge is not inherited. If learning a behaviour helps an agent survive, selection favours genomes that start closer to it, and over generations the behaviour can become innate. We tested this with agents in a 10x10 grid world with walls, hazards (reward −1) and a goal (+1). Each agent is a linear Q-learner whose weight matrix maps what it senses around it to the four moves. A genetic algorithm evolves the starting weights; agents learn during their lifetime, but only the starting weights are passed on. We also measured innate fitness: the same genome on the same grids with learning switched off.

We compared GA + learning with GA alone (learning off), 5 seeds each, 50 generations, each genome tested on 3 grids.

Learning clearly changed what evolution built in. In the GA + learning runs, the inherited weights for stepping into a hazard (e.g. right × hazard_right) started at 0 and moved steadily toward the negative values that learning found, closing most of the gap by generation 50 (Figure 2). Hazard avoidance that started out learned became partly innate.

However, learning did not make good behaviour innate faster. GA alone reached higher innate fitness (mean −8.6 at generation 50 vs. −29.6, Figure 1), likely because without learning, selection acts directly on innate behaviour, while learning hides a weak genome's mistakes and weakens that pressure. With learning, fitness stayed high from generation 0, while GA alone started near −175.

So our results support assimilation of specific weights but not faster evolution overall. Limitations: only 5 seeds, one outlier seed (−100.6), one lifespan, and noisy innate fitness.

![Figure 1](fig_comparison.png)
*Figure 1: Mean fitness (left) and innate fitness (right) over 50 generations, GA + learning vs. GA alone, averaged over 5 seeds.*

![Figure 2](fig_assimilation.png)
*Figure 2: Inherited (blue) and learned (orange) values of two hazard-avoidance weights in GA + learning runs. The genome moves toward the learned value: assimilation.*

![Figure 3](fig_weights.png)
*Figure 3: Mean weights from a single 20-generation run: genome at generation 0, after learning at generation 0, and genome at generation 19. Red = avoid, blue = prefer.*
