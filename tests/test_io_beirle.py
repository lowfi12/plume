from plume import io_beirle

SAMPLE = """# Catalog of NOx point sources v2.0
# Column 1: Rank of NOx point source
rank,lat,lon,E,err,months_significant,power_plants,cities
1,-26.2875,29.1625,2.7620,0.4669,39,Matla power station;Kriel power station,
173,42.6875,21.0625,0.4763,0.0858,30,Kosovo A Coal Power Plant Kosovo,
"""


def test_reads_past_comments(tmp_path):
    path = tmp_path / "catalog.csv"
    path.write_text(SAMPLE)
    catalog = io_beirle.read_catalog(path)
    assert list(catalog.columns) == [
        "rank",
        "lat",
        "lon",
        "E",
        "err",
        "months_significant",
        "power_plants",
        "cities",
    ]
    assert len(catalog) == 2


def test_box_finds_only_target(tmp_path):
    path = tmp_path / "catalog.csv"
    path.write_text(SAMPLE)
    found = io_beirle.sources_in_box(io_beirle.read_catalog(path), 42.6, 42.75, 21.0, 21.15)
    assert list(found["rank"]) == [173]
