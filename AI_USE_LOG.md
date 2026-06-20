# AI-Assisted Scientific Programming Log

**Course Code:** ICS 2207 — Scientific Computing  
**Project:** HydroSense-Kenya Smart Irrigation Capstone Engine  
**Purpose:** Documents the use of AI tools for code layout templates, syntax checks, and testing configurations.

---

## Levels 1 & 2: Problem Framing and Vectorization
* **AI Tool Intent:** Assisted in translating mathematical soil water balance formulas into clean NumPy syntax.
* **Initial Prompt:** *"How can I convert a standard Python loop calculation into a vectorized NumPy array operation to improve runtime performance?"*
* **Modifications Made:** Adapted the array indexing template to reference project database column labels like `soil_moisture_pct`.
* **Validation Method:** Tested execution speeds in a Jupyter cell using `%%timeit` to ensure the logic was optimized.

## Level 3: Linear Systems Analysis
* **AI Tool Intent:** Provided structural references for writing a native LU Decomposition matrix loop from scratch.
* **Initial Prompt:** *"Show an example of how to implement a native LU Decomposition matrix solver in Python without external engineering packages."*
* **Modifications Made:** Refactored the template to handle standard row operations manually using native nested loops and baseline array structures.
* **Validation Method:** Multiplied the output vector back against the coefficient matrix ($A \cdot x$) to confirm a perfect match with target constraints.

## Level 4: Scientific Visualization
* **AI Tool Intent:** Assisted with Matplotlib layout adjustments for multi-plot subplot grids.
* **Initial Prompt:** *"What is the correct Matplotlib syntax to arrange a multi-plot layout alongside a 3D scatter plot smoothly?"*
* **Modifications Made:** Configured plot labels with local agricultural metric units (°C, mm, LPM) and applied `plt.tight_layout()` to clean up whitespace.
* **Validation Method:** Generated the visualization layout in the IDE to ensure all spatial axes and labels scaled without overlapping.

## Level 5: Simulations and Optimization
* **AI Tool Intent:** Generated baseline logic templates for numerical integration steps and cost-minimization loops.
* **Initial Prompt:** *"Provide a clean loop example for an iterative minimization function balancing numeric optimization constraints."*
* **Modifications Made:** Substituted all boilerplate dummy constants with realistic parameter ranges tied to local crop evaporation rates ($E_t$).
* **Validation Method:** Verified terminal logs to ensure the iterative optimization loop stabilized cleanly within hardware limits.
 
