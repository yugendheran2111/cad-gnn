# Stage 12: Natural-language CAD queries

The viewer's command bar accepts short English requests such as "Show fillets", "Show
cylindrical cut faces" or "How many neighbours does face 12 have?".

The interface is a **deterministic rule-based command parser**. It involves:

- no language model, cloud API or network access;
- no LangChain;
- no additional machine-learning model.

User text is never executed: it is normalised and matched against fixed regular
expressions. The match becomes a typed command, which is validated and then dispatched to
existing viewer methods. The same input always produces the same command and the same
response.

![Query demo](../assets/screenshots/bracket_query_demo.png)

## Architecture (`src/cad_gnn/queries/`)

| Module | Role |
|---|---|
| `parser.py` | Normalisation, intent recognition, entity extraction and numeric thresholds. Produces a `QueryCommand`. |
| `vocabulary.py` | Aliases for operations, surface types, display modes and views; example queries. |
| `model.py` | Typed structures: `Intent`, `Range` (bounds with explicit inclusivity), `FaceFilter`, `QueryCommand`, `QueryResult`. |
| `facts.py` | Per-face measured facts (surface type, area in mm², neighbours, shared edges) and model outputs. |
| `executor.py` | Validation and execution through `ViewerController`; builds the response text. |
| `engine.py` | Facade (`ask`), context-sensitive suggestions and history. Thresholds come from `configs/config.yaml`. |

The steps of the pipeline are:

1. **Normalisation.** Lower-case; British and US spellings unified ("neighbors" →
   "neighbours"); units unified ("mm²", "mm^2", "sq mm" → `mm2`; "cm²" → `cm2`); `%` and
   comparison symbols separated; punctuation removed.
2. **Intent recognition.** Ordered rules, the most specific first:
   - help and resets;
   - views, fit and rotation;
   - clearing the selection;
   - face-specific queries;
   - edges and display modes;
   - "show all";
   - statistics;
   - face filters.
3. **Entity extraction.**
   - Operation aliases are matched longest-first, and matched text is consumed, so
     "extruded cuts" never also matches "extruded".
   - Surface aliases.
   - Face ids: `face 12`, `face #12`, or "the selected face".
   - Thresholds: a comparison word, a number and a unit or context word.
4. **Validation.** The executor checks that:
   - a model is loaded and predictions exist where they are needed;
   - face ids are valid (zero-based, `0 … n-1`);
   - a face is selected when a query refers to "the selected face";
   - the requested mode is available.
5. **Execution** through `ViewerController`, which wraps `CadScene`:
   - `filter_faces` / `show_all_faces`;
   - `select_face`;
   - `set_display_mode`;
   - `view`, `fit` and `reset_view`;
   - `set_edges_visible`;
   - `reset_all`.

   The Qt window subclasses the controller to keep its checkboxes and mode buttons in
   sync.
6. **Response.** Every number in a response is computed from the loaded part.

## Supported queries

### Predicted operations

| Query | Classes |
|---|---|
| show cut faces / all cuts / extruded cuts | CutSide + CutEnd |
| show CutSide / CutEnd | that class |
| show extrusions / extrusion faces / additive extrusions | ExtrudeSide + ExtrudeEnd |
| show extrusion side faces / extrusion end faces | ExtrudeSide / ExtrudeEnd |
| show fillets / rounded faces predicted as fillets | Fillet |
| show chamfers | Chamfer |
| show revolved faces / revolve side / revolve end faces | RevolveSide + RevolveEnd, or one of them |
| show fillets and chamfers | Fillet or Chamfer |
| hide cut faces, hide fillets | removes them from the current view |
| show everything, show all faces | restores the complete component |

The aliases map to the class **names** of the verified eight-class mapping. Class
indices are resolved from the loaded predictions, so no class id is hardcoded.

### Geometry (measured B-Rep attributes)

| Query | Attribute |
|---|---|
| planar, cylindrical, conical, spherical, toroidal, B-spline faces | exact surface type |
| curved faces | every non-planar type |
| faces larger than 100 mm², smaller than 50 mm² (cm² converted) | measured `area_mm2` |
| the largest face / the smallest valid face | measured area, valid values only |
| faces with more than 4 neighbours | B-Rep adjacency |

Geometric queries use the **original measured attributes**:

- the surface-type one-hot;
- the diagnostic `area_mm2`;
- the B-Rep adjacency.

They never use the normalised model inputs. Masked measurements are excluded, and the
response says how many were excluded. A measurement is masked when:

- the file's length units are unknown;
- or the area is not finite or not positive.

### Faces and topology

- `select face 12`;
- `highlight face 12`;
- `show details of face 12`;
- `show neighbours / neighbors / adjacent faces of face 12`;
- `show shared edges of face 12`;
- `show neighbours of the selected face`;
- `how many neighbours does face 12 have?`

Face ids are the canonical zero-based ids used everywhere else in the viewer. Parallel
shared edges (two faces joined by several edges) are kept distinct. An isolated face
gets an explicit "no neighbouring faces" answer.

### Scores and statistics

- show confidence map;
- show faces below 70% confidence;
- show predictions above 90%;
- show uncertain faces (score < 0.60);
- show high-confidence faces (score ≥ 0.90);
- how many faces / cut faces / fillets / chamfer faces are there?
- what is the average prediction score?
- show the least / most confident face;
- what is the total surface area?

The default thresholds are set in `configs/config.yaml` under `queries` (`low_score: 0.60`,
`high_score: 0.90`). Every score response states that scores are **uncalibrated softmax
values**.

Count answers are **face counts**. Each one says that one fillet, hole or cut usually
spans several faces, so a face count is not a count of physical features or CAD
operations. "How many holes are there?" returns the predicted cut-face count, with an
explicit statement that this is not a hole count.

### Viewer control

- show original CAD / predictions / ground truth / errors / graph;
- show / hide edges;
- reset view, reset everything;
- isometric / front / top view;
- fit model;
- start / stop rotation;
- clear selection;
- show all faces;
- help.

When verified labels do not exist, "show ground truth" and "show errors" explain why and
leave the display mode unchanged. This applies to every external STEP file, including the
bracket.

## Combination semantics

- **Different kinds of condition are combined with AND.** For example, "show cylindrical
  cut faces" means the surface is cylindrical AND the predicted class is CutSide or
  CutEnd. "Show fillets below 80% confidence" means Fillet AND score < 0.80.
- **Several values of the same kind are combined with OR.** "Fillets and chamfers" means
  Fillet OR Chamfer, and "planar and cylindrical faces" means plane OR cylinder.
- **Ambiguous requests are rejected with an explanation, not guessed:**
  - OR between different kinds ("planar faces or fillets");
  - negation ("not", "except", "without");
  - two thresholds on one attribute;
  - an area without a unit.
- Unknown words also give a concise "not supported" response with suggested commands.
  Examples are "make it blue" and "show holes": holes are not a model class.

## Command bar

The command bar sits below the viewport, so the viewport itself is unchanged. It has:

- the input field ("Ask about this CAD model..."); Enter or **Execute** runs the query;
- **Clear**, which restores the complete component;
- Up/Down for the command history;
- a "?" help popup listing every supported query (double-click one to run it);
- a matching-face-count badge and a one-line response.

Suggested query chips depend on context:

- the classes actually predicted;
- whether a face is selected;
- whether low-score faces exist;
- whether ground truth is available.

Chips that do not fit the width are hidden, so the layout still fits at 1366×768.

Ctrl+L or `/` focuses the bar.

In presentation mode (F10) the side panels are hidden, but a compact query bar with
larger text stays visible for screen recording.

Filtering is reversible: the matching faces stay coloured and the others become a
translucent ghost. "Show everything", **Clear** or "reset everything" restores the
complete component.

## Verification

- `tests/test_queries.py` (110 tests) covers:
  - every listed intent, synonyms, capitalisation and singular/plural forms;
  - percentage and area-unit parsing;
  - combined filters, invalid ids, missing selections and empty results;
  - unsupported and ambiguous queries;
  - missing model or predictions, and ground-truth availability;
  - the geometry versus predicted-operation distinction;
  - the exact query-to-viewer execution: matched ids are checked against the scene's
    visibility mask;
  - repeated filters and resets;
  - a check that the modules contain no `eval`/`exec`.
- `results/bracket/query_demo_results.json` records 43 queries on the bracket, with the
  parsed command, response, matched faces and counts (`scripts/bracket_query_demo.py`).
- Real application: queries were typed into the command bar of the running window by
  `scripts/capture_bracket_screenshots.py` and the screenshots inspected; see
  [mounting_bracket.md](mounting_bracket.md).

## Limitations

- Only the listed patterns are understood; this is not open-ended language understanding.
- Only English is supported.
- One threshold per attribute.
- No negation, and no OR across kinds of condition.
- Hiding acts on the current view: "hide fillets" after "show fillets" leaves nothing
  visible, until "show everything".
