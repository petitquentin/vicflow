from importlib.metadata import version

import vicflow


def test_version_comes_from_the_package_metadata():
    assert vicflow.__version__ == version("vicflow")
