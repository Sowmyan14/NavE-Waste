"""NYC ZIP codes must be located from the Census table, not from pgeocode."""
import pytest
from geopy.distance import geodesic

from ewaste_locator import find_recyclers as locator


@pytest.fixture(autouse=True)
def no_pgeocode(monkeypatch):
    def fail():
        raise AssertionError("pgeocode must not be used for NYC ZIP codes")

    monkeypatch.setattr(locator, "zip_database", fail)


# Reference points are well-known places inside each ZIP code.
@pytest.mark.parametrize("zip_code, reference, borough", [
    ("10075", (40.7736, -73.9566), "Manhattan"),  # pgeocode put this at City Hall
    ("11249", (40.7178, -73.9577), "Brooklyn"),   # pgeocode put this in central Brooklyn
    ("10020", (40.7590, -73.9800), "Manhattan"),  # Rockefeller Center
])
def test_zip_is_near_its_neighbourhood(zip_code, reference, borough):
    latitude, longitude, place = locator.locate_zip(zip_code)
    assert geodesic((latitude, longitude), reference).miles < 1.2
    assert place == f"{borough}, NY"


def test_zip_plus_4_is_accepted():
    assert locator.locate_zip("10075-1234") == locator.locate_zip("10075")


def test_unmapped_nyc_zip_asks_for_another():
    with pytest.raises(locator.LocatorError, match="nearby residential ZIP"):
        locator.locate_zip("10108")  # a PO box ZIP code


def test_every_drop_off_site_is_near_its_zip_center():
    centers = locator.nyc_zip_centers()
    for site in locator.load_facilities():
        zip_code = site["address"][-5:]
        if zip_code.isdigit() and zip_code in centers:
            point = (site["latitude"], site["longitude"])
            assert geodesic(point, centers[zip_code]).miles < 3, site["name"]
