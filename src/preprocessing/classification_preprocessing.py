from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parents[2] / 'data' / 'H2.csv'

# --------------------------------------------------------------------------- #
# Columns and versions (notebook section 7.1)
# --------------------------------------------------------------------------- #
NUMERIC_COLS = [
    'LeadTime', 'ArrivalDateYear', 'ArrivalDateWeekNumber', 'ArrivalDateDayOfMonth',
    'StaysInWeekendNights', 'StaysInWeekNights', 'Adults', 'Children', 'Babies',
    'PreviousCancellations', 'PreviousBookingsNotCanceled', 'BookingChanges',
    'DaysInWaitingList', 'ADR', 'RequiredCarParkingSpaces', 'TotalOfSpecialRequests',
]

CONTINENTS = {
    'EUROPE': 'PRT GBR FRA ESP DEU ITA IRL BEL NLD CHE AUT SWE POL DNK NOR FIN RUS ROU CZE HUN GRC UKR BGR HRV '
              'SVK SVN SRB LTU LVA EST LUX ISL BLR MLT ALB MKD BIH MNE MDA AND MCO SMR LIE FRO GIB IMN JEY GGY CYP',
    'ASIA': 'CHN CN JPN IND KOR TUR ISR IRN SAU ARE THA SGP MYS IDN PHL VNM HKG TWN PAK BGD LKA NPL KAZ UZB AZE '
            'ARM GEO LBN JOR IRQ KWT QAT OMN BHR SYR YEM AFG MMR KHM LAO MNG BRN MDV BTN TJK TKM KGZ MAC PRK PSE TMP',
    'AFRICA': 'AGO MOZ MAR DZA TUN EGY ZAF NGA KEN CPV GNB STP CMR CIV SEN GAB GHA TZA UGA ETH ZMB ZWE BWA NAM '
              'MUS SYC MDG RWA BDI COM DJI SDN LBY MLI MRT NER TCD BFA BEN TGO SLE LBR GIN GMB GNQ COG COD CAF ERI '
              'SOM SSD LSO SWZ MWI MYT REU ESH',
    'NORTH AMERICA': 'USA CAN MEX CUB DOM JAM PAN CRI GTM HND SLV NIC BHS BRB TTO PRI BLZ HTI ABW AIA ATG BMU '
                     'CYM DMA GRD GLP KNA LCA MTQ MSR VCT VGB VIR TCA CUW SXM BLM MAF',
    'SOUTH AMERICA': 'BRA ARG CHL COL PER VEN URY ECU BOL PRY GUY SUR',
    'OCEANIA': 'AUS NZL FJI PNG NCL PYF GUM ASM VUT TON WSM',
}
CONTINENT_MAP = {code: name for name, codes in CONTINENTS.items() for code in codes.split()}

MONTHS = ['JANUARY', 'FEBRUARY', 'MARCH', 'APRIL', 'MAY', 'JUNE',
          'JULY', 'AUGUST', 'SEPTEMBER', 'OCTOBER', 'NOVEMBER', 'DECEMBER']
MONTH_MAP = {name: number for number, name in enumerate(MONTHS, 1)}

PERIODS = {'ArrivalDateMonth': 12, 'ArrivalDateWeekNumber': 53, 'ArrivalDateDayOfMonth': 31}
RAW_NUMERIC_COLS = NUMERIC_COLS + ['ArrivalDateMonth']
NEW_COLS = ['TotalNights', 'TotalGuests']
ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + NEW_COLS
ID_COLS = ['Agent', 'Company']
CATEGORY_COLS = ['Meal', 'Continent', 'MarketSegment', 'DistributionChannel', 'ReservedRoomType',
                 'AssignedRoomType', 'DepositType', 'CustomerType']

VERSIONS = {
    'df': [],
    'df2': ['RequiredCarParkingSpaces', 'AssignedRoomType', 'DaysInWaitingList', 'Company',
            'PreviousBookingsNotCanceled', 'PreviousCancellations', 'IsRepeatedGuest', 'BookingChanges', 'ADR'],
}


# --------------------------------------------------------------------------- #
# Data: load, remove duplicates, split, drop invalid TRAIN rows (sections 2-6)
# --------------------------------------------------------------------------- #
def prepare_classification_data(path=DATA_PATH):
    """Return X_train, X_test, y_train, y_test exactly as in the notebook."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df.drop(columns=['ReservationStatus', 'ReservationStatusDate'])
    df = df[~df.duplicated()]

    X = df.drop(columns='IsCanceled')
    y = df['IsCanceled'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # Drop invalid rows from the training data only; the test set keeps every row.
    text = X_train.apply(lambda s: s.str.strip())
    numbers = text[NUMERIC_COLS].apply(pd.to_numeric, errors='coerce')
    missing = text.isin(['NULL', ''])
    drop_reasons = pd.DataFrame({
        'invalid Children': numbers['Children'].isna(),
        'missing Country': missing['Country'],
        'Undefined MarketSegment': text['MarketSegment'] == 'Undefined',
        'Undefined DistributionChannel': text['DistributionChannel'] == 'Undefined',
        'no adult': numbers['Adults'] == 0,
        'zero nights': (numbers['StaysInWeekendNights'] + numbers['StaysInWeekNights']) == 0,
    })
    to_drop = drop_reasons.any(axis=1)
    return X_train[~to_drop], X_test, y_train[~to_drop], y_test


# --------------------------------------------------------------------------- #
# Cleaning step (section 7.2)
# --------------------------------------------------------------------------- #
class Cleaner(BaseEstimator, TransformerMixin):
    def __init__(self, drop=(), cyclical=False):
        self.drop = drop
        self.cyclical = cyclical

    def fit(self, X, y=None):
        data = self._correct(X)
        self.fill_ = {col: data[col].median() for col in RAW_NUMERIC_COLS + ['IsRepeatedGuest']}
        self.fill_.update({col: data[col].mode()[0] for col in CATEGORY_COLS if col != 'Continent'})
        return self

    def transform(self, X):
        data = self._correct(X).fillna(self.fill_)
        data = self._add_features(data)
        if self.cyclical:
            data = self._encode_time(data)
        return data.drop(columns=list(self.drop))

    def _correct(self, X):
        data = X.apply(lambda s: s.astype(str).str.strip().str.replace(r'\s+', ' ', regex=True).str.upper())
        data = data.replace({'NULL': np.nan, '': np.nan, 'NAN': np.nan})
        data['ArrivalDateMonth'] = data['ArrivalDateMonth'].map(MONTH_MAP)

        for col in RAW_NUMERIC_COLS:
            values = pd.to_numeric(data[col], errors='coerce')
            data[col] = values.mask(values < 0)
        data['IsRepeatedGuest'] = pd.to_numeric(data['IsRepeatedGuest'], errors='coerce')

        for col in ['MarketSegment', 'DistributionChannel']:
            data[col] = data[col].replace('UNDEFINED', np.nan)
        for col in ID_COLS:
            data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0).astype(int).astype(str)

        data['Continent'] = data['Country'].map(CONTINENT_MAP).fillna('OTHER')
        return data.drop(columns='Country')

    def _add_features(self, data):
        data['Babies'] = data['Babies'].clip(upper=2)
        data['TotalNights'] = data['StaysInWeekendNights'] + data['StaysInWeekNights']
        data['TotalGuests'] = data['Adults'] + data['Children'] + data['Babies']
        return data

    def _encode_time(self, data):
        for col, period in PERIODS.items():
            angle = 2 * np.pi * data[col] / period
            data[f'{col}_sin'] = np.sin(angle)
            data[f'{col}_cos'] = np.cos(angle)
        return data.drop(columns=list(PERIODS))


# --------------------------------------------------------------------------- #
# Encoding and scaling (section 7.3)
# --------------------------------------------------------------------------- #
def build_preprocessor(version, kind):
    """version: 'df' (all columns) or 'df2' (clean). kind: 'lin' or 'tree'."""
    drop = VERSIONS[version]

    def keep(cols):
        return [col for col in cols if col not in drop]

    if kind == 'lin':
        scaled_cols = [col for col in ALL_NUMERIC_COLS if col not in PERIODS]
        steps = [
            ('numeric', StandardScaler(), keep(scaled_cols)),
            ('category', OneHotEncoder(handle_unknown='ignore', sparse_output=False), keep(CATEGORY_COLS)),
            ('id', OneHotEncoder(max_categories=11, handle_unknown='infrequent_if_exist',
                                 sparse_output=False), keep(ID_COLS)),
        ]
    else:
        steps = [('label', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
                  keep(CATEGORY_COLS + ID_COLS))]

    encoder = ColumnTransformer(steps, remainder='passthrough', verbose_feature_names_out=False)
    encoder.set_output(transform='pandas')
    return Pipeline([('clean', Cleaner(drop=drop, cyclical=kind == 'lin')), ('encode', encoder)])
