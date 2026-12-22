from setuptools import setup

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="fishtext",
    version="0.1.0",
    description="Semantic search over text files (model2vec static embeddings)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    py_modules=["fishtext"],
    python_requires=">=3.8",
    install_requires=[
        "numpy",
        "model2vec",
        "openai",
    ],
    entry_points={
        "console_scripts": [
            "fishtext=fishtext:main",
        ],
    },
)
