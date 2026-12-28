from inference.chat_rules import (asks_about_total, follow_up_query, is_tax_question, nav_lookup_name,
                                  small_talk_reply, stated_risk, trim_unfinished)


def test_small_talk():
    for text in ("hello", "thank you", "namaste", "namaste, mujhe SIP shuru karni hai"):
        reply = small_talk_reply(text)
        assert reply and "END OF CONTEXT" not in reply
    assert small_talk_reply("hello, what is the NAV of HDFC Flexi Cap?") is None


def test_stated_risk():
    assert stated_risk("I am 60 years old, low risk, suggest funds") == "conservative"
    assert stated_risk("and for 10 years?", [{"role": "user", "content": "I want high risk funds"}]) == "aggressive"
    assert stated_risk("suggest funds") is None


def test_routes():
    assert nav_lookup_name("What is the NAV of HDFC Flexi Cap Fund?") == "HDFC Flexi Cap Fund"
    assert nav_lookup_name("What is the NAV of a mutual fund?") is None
    assert is_tax_question("How are equity mutual fund gains taxed?")
    assert is_tax_question("How is tax calculated on equity funds")
    assert not is_tax_question("Which tax saving funds are good?")
    assert not is_tax_question("tax on a gain of 2 lakh")
    assert asks_about_total("How much SIP do I need to reach 1 crore in 15 years?")
    assert not asks_about_total("SIP of 5000 per month")
    previous = [{"role": "user", "content": "What will a SIP of 5000 per month for 10 years become?"}]
    assert follow_up_query("What about for 20 years?", previous) == (
        "What will a SIP of 5000 per month for 20 years become?")


def test_trim_keeps_decimals():
    assert trim_unfinished("Gains above Rs 1.25 Lakh are taxed. Debt funds use Rs 1.") == "Gains above Rs 1.25 Lakh are taxed."
    assert trim_unfinished("Invest Rs. 500 monthly") == "Invest Rs. 500 monthly"
