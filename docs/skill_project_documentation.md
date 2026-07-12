# Python Project Documentation & Commenting Skill

## 📖 Description
This skill enforces best practices in Python project commenting, removes AI slop (redundant or filler comments), and ensures proper generation of `documentation.md` and `architecture.md`.

---

## 📝 Guidelines

### Commenting Best Practices
- Use **docstrings** (`"""..."""`) for modules, classes, and functions.
- Keep comments **concise, relevant, and actionable**.
- Avoid restating obvious code behavior (e.g., `i += 1  # increment i`).
- Place comments **above the code** they describe, not inline unless short.
- Use **TODO/FIXME** tags for actionable future work.
- Remove redundant, vague, or AI-generated filler comments.

### AI Slop Removal
- Strip verbose comments that add no clarity.
- Replace generic AI-style comments with precise technical notes.
- Ensure comments explain **why** code exists, not just **what** it does.

---

## 📂 Deliverables

### documentation.md
- Project overview  
- Installation instructions  
- Usage examples  
- API reference (auto-generated from docstrings if possible)  
- Contribution guidelines  
- License information  

### architecture.md
- High-level system design  
- Module and package structure  
- Data flow diagrams  
- Key dependencies and external integrations  
- Scalability and performance considerations  
- Security and compliance notes  

---

## ⚙️ Workflow
1. Scan project folder for `.py` files.  
2. Audit comments for redundancy, verbosity, or AI slop.  
3. Rewrite comments following best practices.  
4. Auto-generate `documentation.md` from project metadata and docstrings.  
5. Create `architecture.md` based on folder/package structure and design notes.  
6. Validate outputs against project maintainers’ standards.  

---

## 💡 Examples

### Before
```python
# This function adds two numbers together
def add(a, b):
    return a + b
