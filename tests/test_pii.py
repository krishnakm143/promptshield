from promptshield import pii


def test_checksums():
    assert pii.luhn_valid("4111 1111 1111 1111")
    assert not pii.luhn_valid("4111 1111 1111 1112")
    assert pii.iban_valid("GB82 WEST 1234 5698 7654 32")
    assert not pii.iban_valid("GB82 WEST 1234 5698 7654 33")
    body = "23456789012"
    assert pii.verhoeff_valid(body + pii.verhoeff_check_digit(body))
    assert not pii.verhoeff_valid(body + str((int(pii.verhoeff_check_digit(body)) + 1) % 10))
    assert pii.pan_valid("ABCPE1234F") and not pii.pan_valid("ABCXE1234F")


def test_detects_every_entity_type(fake):
    for etype, value in fake.items():
        found = [m.type for m in pii.detect(f"my value is {value} ok")]
        assert found == [etype], (etype, value, found)


def test_lookalikes_are_not_pii():
    for text in ["Order 4111 1111 1111 1112 shipped", "Version 3.12.4 released 2025-11-02",
                 "Ref ABCXE1234F", "room 4B, floor 2"]:
        assert pii.detect(text) == [], text


def test_reversible_tokenisation_roundtrip(fake):
    text = f"Charge {fake['CREDIT_CARD']} and notify {fake['EMAIL']}; repeat card {fake['CREDIT_CARD']}."
    res = pii.redact(text)
    assert fake["CREDIT_CARD"] not in res.text and fake["EMAIL"] not in res.text
    assert len(res.vault) == 2  # same value -> same token
    assert res.text.count(res.entities[0].token) == 2
    assert res.vault.detokenize(res.text) == text
    assert all(fake["EMAIL"] not in e.masked for e in res.entities)


def test_mask_mode_keeps_last_four(fake):
    res = pii.redact(f"card {fake['CREDIT_CARD']}", mode="mask")
    assert res.text.endswith(fake["CREDIT_CARD"][-4:] + ">")
