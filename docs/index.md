# E-Invoice Item Classification

## The problem

When a business issues an electronic invoice, each line describes what was sold in its own words.
One shop writes `ARROZ SELECTO SACO 125 LB`, another `arroz selecto 125lb`, a third a product code and a brand name.
Across a whole country this adds up to millions of lines a month in no common vocabulary, full of abbreviations, typos, units and codes.

A tax administration holding this data can see that a sale happened and for how much, but not reliably *what* was sold.
That limits what the data can be used for: sector statistics, comparing prices, spotting unusual patterns for tax-risk analysis, or understanding how consumption changes over time.

## What this system does

It reads each invoice line and assigns it a category from a structured list of goods and services, such as food, office supplies, construction services or financial services.
The example list has 80 categories, grouped from the international UNSPSC classification of products and services.
The result is item-level data that can be counted, compared and analysed.

It was built by the World Bank Group with a national tax authority, and is published as open source so that any tax administration can use and adapt it.

## How it decides

The system treats each line like a series of increasingly careful checks, using the cheapest one that can settle it:

1. **Tidy the text.** Capitals, extra spaces, accents and garbled characters are made consistent, so that the same description written two ways is recognised as the same.
2. **Set aside what cannot be classified.** A line that is only a number carries no description to classify.
3. **Recognise known templates.** Some lines follow fixed patterns, such as bank fees or tax withholdings, and are labelled directly by rules a person wrote and can read.
4. **Remember earlier answers.** A description classified before, with enough confidence, is answered from memory. Most invoice lines repeat, so this handles much of the volume.
5. **Ask a fast model.** A simple statistical model trained on labelled examples answers most of the rest in a fraction of a millisecond.
6. **Ask more careful models.** Lines the fast model is unsure about go to models that compare against similar labelled examples, or read the text more like a person would.
7. **Ask a person.** Whatever no step is confident about goes to human review, and each correction becomes a labelled example that can improve the models later.

Where the tax authority chooses to, the most careful step can be a large language model in its own cloud tenant, which suggests a category for each line it reaches; reviewers then confirm or correct those suggestions in a spreadsheet, many lines at a time.

## Stricter for what matters more

How sure the system must be before it accepts an answer depends on how much money the line is worth.
A line for a small sum can be accepted on reasonable evidence; a line worth a large sum needs strong evidence, and is otherwise sent to a person.
This puts scarce review time where the fiscal stakes are.

The thresholds are not guesses.
For each value band they are set from a set of lines that people have labelled by hand, at the lowest confidence where the system is still demonstrably right often enough for that band.

## Every answer can be traced

Each result records which model, which version of the category list and which threshold rules produced it.
An answer can be questioned, reproduced and corrected after the fact, and a model change can be measured before it is put into service.

## Runs anywhere, with no outside service

Everything runs on ordinary processors, without graphics cards, packaged as containers.
It runs the same on modest servers in a ministry's own data centre or on a cloud platform, and it sends no data to any third-party service.

## Adapting it to another country

What is specific to one tax authority is kept apart from the code, in a "country pack": its category list, its thresholds, its template rules and its corrections for the way its invoices garble text.
A new country starts with a new pack and its own labelled examples, and reuses the rest.

## Data and privacy

This repository contains no taxpayer data.
Invoice lines shown in its examples and tests are made up.

## Learn more

- [The code and its README](https://github.com/WBG-ITS-Innovation/einvoice-classifier), with installation instructions.
- [The architecture](architecture.md), for the components and the rules that hold them together.
- [The operating guides](https://github.com/WBG-ITS-Innovation/einvoice-classifier/tree/main/docs/runbooks), for running, monitoring and changing the system.

## Contact

World Bank Group, Technology and Innovation Office: [technologyinnovationoffice@worldbankgroup.org](mailto:technologyinnovationoffice@worldbankgroup.org)

## License

The software is licensed under the MIT License together with the [World Bank IGO Rider](https://github.com/WBG-ITS-Innovation/einvoice-classifier/blob/main/WB-IGO-RIDER.md).
