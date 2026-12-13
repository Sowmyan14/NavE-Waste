"""Steps that rest only on other companies' pages are labelled General Advice."""
import pytest

from ewaste_rag.profiles import other_brands_only


@pytest.mark.parametrize("source_ids, brand, labelled", [
    (["apple_iphone_sell"], "redmi", True),
    (["apple_iphone_sell"], "apple", False),
    (["apple_iphone_sell"], None, True),
    (["apple_iphone_sell", "vendor_google", "vendor_samsung"], "samsung", False),
    (["apple_iphone_sell", "vendor_google", "vendor_samsung"], "redmi", True),
    (["playstation_deactivate"], "sony", False),
    (["vendor_xbox"], "microsoft", False),
    (["ftc_phone", "ncsc_second_hand"], "redmi", False),  # no company page at all
    ([], "redmi", False),
])
def test_general_advice_label(source_ids, brand, labelled):
    assert other_brands_only(source_ids, brand) is labelled
