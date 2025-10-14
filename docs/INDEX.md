# Documentation Index

Complete guide to all documentation in this project.

## Quick Links

**Getting Started:**
- [README](../README.md) - Project overview and quick start

**Daily Use:**
- [Quick Reference](quick-reference.md) - Common commands and workflows

**Understanding the System:**
- [Key Concepts](key-concepts.md) - Deep dives into LoRA, PEFT, chat templates, etc.
- [Architecture Decisions](architecture-decisions.md) - Why we built it this way

**Training Your Model:**
- [Training Guide](training-guide.md) - Comprehensive training instructions

**When Things Go Wrong:**
- [Troubleshooting](troubleshooting.md) - Solutions to common issues

**About This Project:**
- [Session Summary](session-summary.md) - How this project was built

---

## Documentation Overview

### For Beginners

Start here if you're new to LLM fine-tuning:

1. **[README](../README.md)** - Understand what this project does
2. **[Key Concepts](key-concepts.md)** - Learn about LoRA, chat templates, and datasets
3. **[Quick Reference](quick-reference.md)** - Try the basic commands
4. **[Training Guide](training-guide.md)** - Train your first model

### For Developers

Building or modifying the system:

1. **[Architecture Decisions](architecture-decisions.md)** - Understand design choices
2. **[Session Summary](session-summary.md)** - See how it was built
3. **[Key Concepts](key-concepts.md)** - Deep technical details
4. **[Troubleshooting](troubleshooting.md)** - Debug issues

### For Daily Use

Already familiar with the system:

1. **[Quick Reference](quick-reference.md)** - Your daily companion
2. **[Troubleshooting](troubleshooting.md)** - When things break
3. **[Training Guide](training-guide.md)** - Advanced training techniques

---

## Document Summaries

### README.md
**What it covers:**
- Project overview and architecture
- Quick start guide
- Technical notes on LoRA and chat templates
- Results and acknowledgments

**Read this when:** First discovering the project or sharing with others

### Architecture Decisions
**What it covers:**
- Design philosophy and key decisions
- Why fluent builder pattern
- Why template-based data format
- When to deviate from these patterns

**Read this when:** Understanding design trade-offs or making changes

### Key Concepts
**What it covers:**
- What is LoRA and PEFT? (with visual examples)
- Why chat templates matter (with comparisons)
- The datasets library explained
- Tokenization process
- Training on Mac vs Colab

**Read this when:** Learning fundamentals or debugging issues

### Quick Reference
**What it covers:**
- Common commands and workflows
- File locations
- Performance benchmarks
- Troubleshooting quick fixes

**Read this when:** Daily development or need a command reminder

### Training Guide
**What it covers:**
- Preparing quality training data
- Hyperparameter explanations
- Running and monitoring training
- Saving and deployment
- Advanced topics

**Read this when:** Training your model or optimizing performance

### Troubleshooting
**What it covers:**
- Installation issues
- Data preparation errors
- Training failures
- Inference issues
- Debugging tips

**Read this when:** Something breaks or unexpected behavior occurs

### Session Summary
**What it covers:**
- What we built and key decisions
- Questions answered during session
- Technical architecture
- Lessons learned

**Read this when:** Understanding project history or onboarding developers

---

## Learning Paths

### Path 1: Just Want to Train a Model

```
1. README (15 min)
2. Quick Reference - Setup (5 min)
3. Add examples to template (30 min)
4. Quick Reference - Training (5 min)
5. Train! (20 min)
```

Total: ~75 minutes to your first trained model

### Path 2: Understanding Everything

```
1. README (15 min)
2. Key Concepts (45 min)
3. Architecture Decisions (30 min)
4. Training Guide (45 min)
5. Session Summary (20 min)
```

Total: ~2.5 hours for deep understanding

### Path 3: Daily Developer

```
Bookmark: Quick Reference
Reference: Troubleshooting (as needed)
Occasional: Training Guide (for advanced techniques)
```

---

## Search Guide

### "How do I...?"

- **Add training examples?** → Quick Reference → Adding Training Examples
- **Train the model?** → Quick Reference → Training
- **Test my model?** → Quick Reference → Testing Your Model
- **Monitor training?** → Training Guide → Monitoring and Evaluation
- **Deploy the model?** → Training Guide → Saving and Deployment

### "What is...?"

- **LoRA?** → Key Concepts → What is LoRA and PEFT?
- **Chat template?** → Key Concepts → Why Chat Templates Matter
- **Datasets library?** → Key Concepts → The Datasets Library
- **PEFT?** → Key Concepts → What is LoRA and PEFT?

### "Why...?"

- **Use the fluent pattern?** → Architecture Decisions → Fluent Builder Pattern
- **Not a LoRA config class?** → Architecture Decisions → No Separate LoRA Config Class
- **Template format?** → Architecture Decisions → Template-Based Data Format
- **Datasets library?** → Architecture Decisions → Datasets Library Integration

### "Something broke!"

- **Any error** → Troubleshooting → Search for your error type
- **Training issues** → Troubleshooting → Training Issues
- **Installation problems** → Troubleshooting → Installation Issues
- **Model not generating well** → Troubleshooting → Inference Issues

---

## Documentation Maintenance

### Keep Up to Date

When you change code, update relevant docs:
- New features → Update Quick Reference
- Bug fixes → Update Troubleshooting
- Architecture changes → Update Architecture Decisions
- New concepts → Update Key Concepts or add new guide

### Documentation Standards

- Use clear, concise language
- Include working code examples
- Explain "why" not just "how"
- Add troubleshooting for predictable issues
- Keep Quick Reference truly quick
- Put detailed explanations in appropriate guides

---

## Files at a Glance

```
docs/
├── INDEX.md                      # This file - navigation hub
├── architecture-decisions.md     # Design philosophy (10 decisions)
├── key-concepts.md              # Deep dives (5 major topics)
├── quick-reference.md           # Daily commands (< 5 min lookup)
├── training-guide.md            # Complete training workflow
├── troubleshooting.md           # Problem solving (20+ issues)
└── session-summary.md           # Project history and rationale
```

**Total documentation:** ~8,000 words covering everything you need

---

## Quick Start for Documentation

**New user:** Start with README → Quick Reference → Train

**Developer:** Read Architecture Decisions → Session Summary → Code

**Stuck:** Check Troubleshooting first, then relevant guide

**Learning:** Read Key Concepts → Training Guide → Experiment

---

## Feedback and Improvements

Documentation is never finished. If you:
- Find unclear sections
- Discover missing information
- Have suggestions for improvement
- Want to add examples

Feel free to update and improve! Good documentation helps everyone.

---

## Version History

**v1.0** (Current)
- Complete initial documentation
- Covers full training pipeline
- Includes troubleshooting guide
- Session summary included

**Future versions:**
- Add deployment guide
- Add evaluation framework docs
- Add multi-domain training guide
- Add API server documentation
