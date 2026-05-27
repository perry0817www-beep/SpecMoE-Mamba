from setuptools import setup, find_packages


def read_requirements():
    with open("requirements.txt", encoding="utf-8") as f:
        return [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        ]


setup(
    name="specmoe-mamba",
    version="0.1.0",
    packages=find_packages(),
    install_requires=read_requirements(),
    author="<AUTHOR_NAME>",
    author_email="<AUTHOR_EMAIL>",
    description="Multi-Feature Enhancement Network for underwater image enhancement",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/<USERNAME>/<REPOSITORY>",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)
