
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERICAL_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "CustomerType",
    "Agent",
    "Company",
]


def build_preprocessor(numerical=NUMERICAL_FEATURES, categorical=CATEGORICAL_FEATURES):

    # Numerical preprocessing
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical preprocessing
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # Categories with < 50 training rows are merged into one "infrequent" column
            ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)),
        ]
    )

    # Combine both pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical),
            ("cat", categorical_pipeline, categorical),
        ]
    )

    return preprocessor


def build_pca_preprocessor(variance=0.95):

    # PCA needs a dense matrix, so the one-hot output is not kept sparse
    columns = build_preprocessor().set_params(sparse_threshold=0)

    # Keep the fewest components that explain `variance` of the training data
    return Pipeline([("columns", columns), ("pca", PCA(n_components=variance, random_state=42))])


def build_lda_preprocessor():

    # LDA also needs a dense matrix
    columns = build_preprocessor().set_params(sparse_threshold=0)

    # LDA gives at most (classes - 1) components: 2 classes -> 1 component
    return Pipeline([("columns", columns), ("lda", LinearDiscriminantAnalysis(n_components=1))])
