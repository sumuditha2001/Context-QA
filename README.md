# LangChain RAG Guide

## Install Dependencies

Before installing the packages listed in `requirements.txt`, there are a few platform-specific steps you should follow.


### Windows Users

Install the Microsoft C++ Build Tools by following [this guide](https://github.com/bycloudai/InstallVSBuildToolsWindows?tab=readme-ov-file). Make sure to complete the steps to set the environment variable path properly.

### Install Python Packages

Once the above steps are done, install all dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Install markdown-related dependencies:

```bash
pip install "unstructured[md]"
```

Install NLTK packages needed for natural language processing:

```python
import nltk

nltk.download("averaged_perceptron_tagger_eng")
nltk.download("punkt_tab")
```

## Create the Database

Generate the Chroma database:

```bash
python create_database.py
```

## Query the Database

Run queries against your Chroma DB:

```bash
python query_data.py "How does Alice meet the Mad Hatter?"
```

> **Note:** You must have an OpenAI account and set your OpenAI API key as an environment variable for queries to work.
