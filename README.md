# Rat HexMaze start-node generator

A Streamlit app that generates randomised start locations for rat HexMaze sessions
and checks each sequence against the rules in the HexMaze worksheet protocol.

## Install and run

```bash
git clone https://github.com/Sachuriga/HM_rat_random_node_generator.git
cd HM_rat_random_node_generator
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Usage

1. Enter the rat ID, the experiment day, the rat type and the session type.
2. Choose the goal node, or both goals where the session needs them.
3. Optionally add the previous session's start nodes and goal, so they can be avoided.
4. Fill in the values for the Excel columns.
5. Click **Generate Sequence** and read the protocol compliance check.

| Session type | Goals |
| --- | --- |
| Normal | One goal |
| NGL (New Goal Location) | Ephys rats: old goal, then new goal in the same session. Non-ephys rats: one goal |
| PT (Probe Trial) | Current goal, plus the old goal used to place the first start node |

The default is 30 trials for ephys rats and 20 for non-ephys rats. Above roughly 30,
the maze may not have enough valid start nodes, and the app reports an error.

The result can be pasted into Excel as a tab-separated table, or downloaded as CSV
or XLSX. The maze map can be downloaded as PNG.

## Main rules

- Start nodes are never on the goal island.
- Islands are randomised in blocks of three trials, using each remaining island once per block.
- Start nodes are at least 4 steps from the current goal.
- Nodes 213, 214, 215, 220, 305, 310, 311 and 312 are never used as a start or a goal.

A failed mandatory rule stops the output. Rules that the protocol allows to give way
are shown as warnings.

## Maze layout

The default layout is `node_list_new.csv`. To try another one, upload a CSV in the
sidebar with the columns node ID, x and y, and no header row. The first digit of the
node ID is the island number (1 to 4).

## Tests

```bash
python -m pytest
```

## Files

- `app.py`: Streamlit interface and sequence generation
- `protocol_utils.py`: protocol rules and compliance checks
- `maze_layout.py`: layout loading and validation
