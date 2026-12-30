"""SMS templates modelled on the public formats of Indian banks, card issuers and UPI apps.

Phone numbers and URLs are left out on purpose. Each template fixes the direction and the counterparty kind, so the
label is fully determined by the values drawn for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from forge.data.ledger.schema import Direction


class Kind(StrEnum):
    SHOP = "shop"  # merchant purchase, category from the merchant catalog
    PERSON = "person"  # P2P transfer
    SALARY = "salary"
    REFUND = "refund"
    ATM = "atm"


class AmountFmt(StrEnum):
    PLAIN2 = "plain2"  # 1234.50
    INDIAN2 = "indian2"  # 1,234.50 (Indian lakh grouping: 1,23,456.00)
    TRIM = "trim"  # 1234 when whole, else 1234.50
    ONE_DP = "one_dp"  # 1234.5 (SBI style), only used with amounts that have at most 1 decimal


class MerchantStyle(StrEnum):
    NAME = "name"
    UPPER = "upper"
    VPA = "vpa"


@dataclass(frozen=True)
class Template:
    id: str
    bank: str
    direction: Direction
    kind: Kind
    text: str
    amount_fmt: AmountFmt
    date_fmt: str
    merchant_style: MerchantStyle | None
    has_balance: bool = False
    date_upper: bool = False


D, C = Direction.DEBIT, Direction.CREDIT
P2, IN2, TR, D1 = AmountFmt.PLAIN2, AmountFmt.INDIAN2, AmountFmt.TRIM, AmountFmt.ONE_DP
NAME, UP, VPA = MerchantStyle.NAME, MerchantStyle.UPPER, MerchantStyle.VPA

TEMPLATES: tuple[Template, ...] = (
    # HDFC Bank
    Template(
        "hdfc_upi_sent",
        "HDFC Bank",
        D,
        Kind.SHOP,
        "Sent Rs.{amt}\nFrom HDFC Bank A/C *{acct4}\nTo {merchant}\nOn {date}\nRef {ref}",
        P2,
        "%d/%m/%y",
        NAME,
    ),
    Template(
        "hdfc_upi_p2p",
        "HDFC Bank",
        D,
        Kind.PERSON,
        "Money Sent! Rs.{amt} from HDFC Bank A/c **{acct4} to {merchant} on {date}. UPI Ref:{ref}",
        P2,
        "%d-%m-%y",
        VPA,
    ),
    Template(
        "hdfc_card_spent",
        "HDFC Bank",
        D,
        Kind.SHOP,
        "Spent Rs.{amt} On HDFC Bank Card {acct4} At {merchant} On {date}:{time} Not You? Block card now",
        P2,
        "%Y-%m-%d",
        UP,
    ),
    Template(
        "hdfc_neft_credit",
        "HDFC Bank",
        C,
        Kind.SALARY,
        "Update! INR {amt} deposited in HDFC Bank A/c XX{acct4} on {date} for NEFT Cr-{ref}-{merchant}."
        " Avl bal INR {bal}.",
        IN2,
        "%d-%b-%y",
        UP,
        has_balance=True,
        date_upper=True,
    ),
    # State Bank of India
    Template(
        "sbi_upi_debit",
        "SBI",
        D,
        Kind.SHOP,
        "Dear UPI user A/C X{acct4} debited by {amt} on date {date} trf to {merchant} Refno {ref}. -SBI",
        D1,
        "%d%b%y",
        UP,
    ),
    Template(
        "sbi_upi_credit",
        "SBI",
        C,
        Kind.PERSON,
        "Dear SBI UPI User, ur A/cX{acct4} credited by Rs{amt} on {date} by (Ref no {ref}) from {merchant}",
        D1,
        "%d%b%y",
        VPA,
    ),
    Template(
        "sbi_atm",
        "SBI",
        D,
        Kind.ATM,
        "Dear Customer, Rs.{amt} withdrawn at ATM from A/c X{acct4} on {date}. Avl Bal Rs.{bal}. -SBI",
        TR,
        "%d-%m-%Y",
        None,
        has_balance=True,
    ),
    Template(
        "sbi_card_txn",
        "SBI Card",
        D,
        Kind.SHOP,
        "Rs.{amt} spent on your SBI Credit Card ending {acct4} at {merchant} on {date}. Trxn. not done by"
        " you? Report it.",
        IN2,
        "%d/%m/%y",
        UP,
    ),
    # ICICI Bank
    Template(
        "icici_debit_bal",
        "ICICI Bank",
        D,
        Kind.SHOP,
        "ICICI Bank Acct XX{acct4} debited for Rs {amt} on {date}; {merchant} credited. UPI:{ref}. Avl Bal Rs {bal}.",
        P2,
        "%d-%b-%y",
        NAME,
        has_balance=True,
        date_upper=True,
    ),
    Template(
        "icici_credit",
        "ICICI Bank",
        C,
        Kind.PERSON,
        "Dear Customer, Acct XX{acct4} is credited with Rs {amt} on {date} from {merchant}. UPI:{ref}-ICICI Bank.",
        P2,
        "%d-%b-%y",
        NAME,
        date_upper=True,
    ),
    Template(
        "icici_cc_spent",
        "ICICI Bank",
        D,
        Kind.SHOP,
        "INR {amt} spent using ICICI Bank Card XX{acct4} on {date} on {merchant}. Avl Limit: INR {limit}.",
        IN2,
        "%d-%b-%y",
        UP,
        date_upper=True,
    ),
    # Axis Bank
    Template(
        "axis_upi_debit",
        "Axis Bank",
        D,
        Kind.SHOP,
        "INR {amt} debited\nA/c no. XX{acct4}\n{date}, {time}\nUPI/P2M/{ref}/{merchant}\nNot you? SMS BLOCK",
        P2,
        "%d-%m-%y",
        UP,
    ),
    Template(
        "axis_cc_spent",
        "Axis Bank",
        D,
        Kind.SHOP,
        "Spent\nCard no. XX{acct4}\nINR {amt}\n{date} {time}\n{merchant}\nAvl Lmt INR {limit}",
        IN2,
        "%d-%m-%y",
        UP,
    ),
    Template(
        "axis_salary",
        "Axis Bank",
        C,
        Kind.SALARY,
        "INR {amt} credited to A/c no. XX{acct4} on {date} by {merchant} (NEFT). Avl Bal INR {bal}",
        IN2,
        "%d-%m-%Y",
        UP,
        has_balance=True,
    ),
    # Kotak Mahindra Bank
    Template(
        "kotak_sent",
        "Kotak Bank",
        D,
        Kind.PERSON,
        "Sent Rs.{amt} from Kotak Bank AC X{acct4} to {merchant} on {date}.UPI Ref {ref}. Not you, report it.",
        P2,
        "%d-%m-%y",
        VPA,
    ),
    Template(
        "kotak_received",
        "Kotak Bank",
        C,
        Kind.PERSON,
        "Received Rs.{amt} in your Kotak Bank AC X{acct4} from {merchant} on {date}.UPI Ref:{ref}.",
        P2,
        "%d-%m-%y",
        VPA,
    ),
    # Punjab National Bank
    Template(
        "pnb_debit",
        "PNB",
        D,
        Kind.SHOP,
        "A/c XX{acct4} debited INR {amt} Dt {date} {time} thru UPI:{ref}/{merchant}. Bal INR {bal}. -PNB",
        P2,
        "%d-%m-%y",
        UP,
        has_balance=True,
    ),
    Template(
        "pnb_refund",
        "PNB",
        C,
        Kind.REFUND,
        "A/c XX{acct4} credited INR {amt} Dt {date} refund from {merchant} Ref {ref}. Bal INR {bal} -PNB",
        P2,
        "%d-%m-%y",
        UP,
        has_balance=True,
    ),
    # Bank of Baroda
    Template(
        "bob_debit",
        "Bank of Baroda",
        D,
        Kind.SHOP,
        "Rs.{amt} Dr. from A/C XXXXXX{acct4} and Cr. to {merchant}. Ref:{ref}. AvlBal:Rs{bal}({date} {time}) - BOB",
        TR,
        "%Y:%m:%d",
        VPA,
        has_balance=True,
    ),
    Template(
        "bob_credit",
        "Bank of Baroda",
        C,
        Kind.PERSON,
        "Rs.{amt} Credited to A/c ...{acct4} thru UPI/{ref} by {merchant}. Total Bal:Rs.{bal} CR.({date}) - BOB",
        TR,
        "%d-%m-%Y",
        VPA,
        has_balance=True,
    ),
    # Canara Bank
    Template(
        "canara_debit",
        "Canara Bank",
        D,
        Kind.SHOP,
        "An amount of INR {amt} has been DEBITED to your account XXX{acct4} on {date} towards {merchant}."
        " Total Avail.bal INR {bal}. - Canara Bank",
        IN2,
        "%d/%m/%Y",
        UP,
        has_balance=True,
    ),
    Template(
        "canara_credit",
        "Canara Bank",
        C,
        Kind.SALARY,
        "An amount of INR {amt} has been CREDITED to your account XXX{acct4} on {date} from {merchant}."
        " Total Avail.bal INR {bal}. - Canara Bank",
        IN2,
        "%d/%m/%Y",
        UP,
        has_balance=True,
    ),
    # Union Bank of India
    Template(
        "union_debit",
        "Union Bank",
        D,
        Kind.SHOP,
        "A/c *{acct4} Debited for Rs:{amt} on {date} by Mob Bk ref no {ref} Avl Bal Rs:{bal}. Paid to {merchant}"
        " -Union Bank of India",
        P2,
        "%d-%m-%Y",
        VPA,
        has_balance=True,
    ),
    # IDFC FIRST Bank
    Template(
        "idfc_debit",
        "IDFC FIRST Bank",
        D,
        Kind.SHOP,
        "Your A/C XXXXXXX{acct4} has been debited by INR {amt} on {date} for UPI txn to {merchant}. New bal: INR {bal}",
        IN2,
        "%d-%b-%Y",
        NAME,
        has_balance=True,
    ),
    Template(
        "idfc_atm",
        "IDFC FIRST Bank",
        D,
        Kind.ATM,
        "INR {amt} withdrawn from your A/C XXXXXXX{acct4} at ATM on {date} {time}. New bal: INR {bal}",
        IN2,
        "%d-%b-%Y",
        None,
        has_balance=True,
    ),
    # Yes Bank
    Template(
        "yes_debit",
        "Yes Bank",
        D,
        Kind.SHOP,
        "INR {amt} debited from A/c {acct4} on {date} at {merchant}. Avl Bal: INR {bal}. -YES BANK",
        P2,
        "%d-%b-%Y",
        UP,
        has_balance=True,
        date_upper=True,
    ),
    # IndusInd Bank
    Template(
        "indusind_cc",
        "IndusInd Bank",
        D,
        Kind.SHOP,
        "Transaction of INR {amt} done on your IndusInd Credit Card XX{acct4} at {merchant} on {date}."
        " Available limit INR {limit}",
        IN2,
        "%d/%m/%Y",
        NAME,
    ),
    Template(
        "indusind_refund",
        "IndusInd Bank",
        C,
        Kind.REFUND,
        "INR {amt} refund from {merchant} credited to your IndusInd Bank A/c XX{acct4} on {date}.",
        IN2,
        "%d/%m/%Y",
        NAME,
    ),
    # UPI apps and wallets
    Template(
        "phonepe_paid",
        "PhonePe",
        D,
        Kind.SHOP,
        "Paid ₹{amt} to {merchant} on {date} using PhonePe. UPI Ref: {ref}",
        TR,
        "%d %b %Y",
        NAME,
    ),
    Template(
        "phonepe_received",
        "PhonePe",
        C,
        Kind.PERSON,
        "Received ₹{amt} from {merchant} on {date} in your bank a/c XX{acct4} via PhonePe.",
        TR,
        "%d %b %Y",
        NAME,
    ),
    Template(
        "paytm_paid",
        "Paytm Payments Bank",
        D,
        Kind.SHOP,
        "Rs.{amt} paid to {merchant} from Paytm Payments Bank a/c XX{acct4} on {date}. Ref: {ref}. Balance: Rs.{bal}",
        TR,
        "%d-%m-%Y",
        NAME,
        has_balance=True,
    ),
    Template(
        "paytm_refund",
        "Paytm Payments Bank",
        C,
        Kind.REFUND,
        "Refund of Rs.{amt} from {merchant} received in Paytm Payments Bank a/c XX{acct4} on {date}.",
        TR,
        "%d-%m-%Y",
        NAME,
    ),
    Template(
        "amazonpay_paid",
        "Amazon Pay",
        D,
        Kind.SHOP,
        "You paid ₹{amt} to {merchant} via Amazon Pay UPI from a/c ending {acct4} on {date}. Ref {ref}",
        IN2,
        "%d-%b-%Y",
        NAME,
    ),
)
