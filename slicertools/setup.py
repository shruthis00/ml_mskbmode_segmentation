import setuptools
 
with open("README.md", "r") as fh:
    long_description = fh.read()
 
setuptools.setup(
    name="segtools",
    version="0.0.0",
    author="Wren Wightman",
    author_email="wren.wightman@duke.edu",
    description="helper functions and packages for 3D-slicer AI segmentation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=setuptools.find_packages(),
    python_requires='>=3.9',
    install_requires=[
        'numpy',
        'hdf5storage',
        'h5py'
    ],
)