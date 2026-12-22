# CatanGNN-AI
Catan Development + AI (Deep Learning Project).
Now:
At this moment I'm implementing a version where I'm applying Reinforcement Learning techniques, in particular DQN. Giacomo Ettore Rocco

## To do: conform the rules to Colonist

The rules must match the 1v1 mode of Colonist. This has to be done before training, because the rules change what the agents learn.

Different from Colonist 1v1:
- [ ] On a 7, only players with 10 or more cards discard half of them (now: 7 or more).
- [ ] The robber must move to another tile (now it can stay where it is).
- [ ] Friendly robber: it cannot hit players with fewer than 3 visible points (now missing).
- [ ] Balanced dice (now: two normal dice).

To check on Colonist first:
- [ ] Playing a development card before rolling the dice (now impossible: the dice are rolled as soon as the turn starts).
- [ ] What happens when the bank runs out of a resource (now the last cards go to whoever is served first).
- [ ] Trades between players (now there are none).

References: [Colonist 1v1 guide](https://blog.colonist.io/ranked-1v1-comprehensive-strategy-guide-colonist-io/), [Colonist FAQ](https://colonist.instantdocsbase.com/doc/faq), [Colonist base rules](https://colonist.io/catan-rules).


