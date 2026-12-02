from typing import Any, Tuple, cast
import numpy as np
import matplotlib.pyplot as plt
from numpy.typing import NDArray
import pyod
from pyod.models import combination as pyodcomb
from pyod.models import knn as pyodknn
from pyod.models import lof as pyodlof
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from scipy.stats import alpha
from sklearn.datasets import make_blobs
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, train_test_split
from sklearn.preprocessing import StandardScaler
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
import scipy
from sklearn.svm import OneClassSVM
from sklearn.pipeline import Pipeline

# chosen by fair dice rol
# guranteed to be random
RANDOM_SEED = 4


def plot3d(ax, x, y):
    inl = y == 0
    out = y == 1
    ax.scatter(x[inl, 0], x[inl, 1], x[inl, 2], alpha=0.6, c="blue")
    ax.scatter(x[out, 0], x[out, 1], x[out, 2], alpha=0.6, c="red")


def ex1():
    TRAINING_CNT = 300
    TESTING_CNT = 200
    CONTAMINATION = 0.15
    x_train, x_test, y_train, y_test = pyod.utils.data.generate_data(
        TRAINING_CNT,
        TESTING_CNT,
        3,
    )
    x_train = cast(np.ndarray, x_train)
    x_test = cast(np.ndarray, x_test)
    y_train = cast(np.ndarray, y_train)
    y_test = cast(np.ndarray, y_test)

    ocsvm = OCSVM()
    ocsvm.fit(x_train, y_train)
    y_pred = ocsvm.decision_function(x_test)
    print(y_pred)
    #    print(y_pred)
    print(f"roc_auc_score ocsvm: {roc_auc_score(y_test, y_pred)}")

    fig = plt.figure()

    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.set_title("train set")
    plot3d(ax, x_train, y_train)

    ax = fig.add_subplot(2, 2, 2, projection="3d")
    ax.set_title("ocsvm pred train")
    plot3d(ax, x_train, ocsvm.predict(x_train))

    ax = fig.add_subplot(2, 2, 3, projection="3d")
    ax.set_title("test set")
    plot3d(ax, x_test, y_test)

    ax = fig.add_subplot(2, 2, 4, projection="3d")
    ax.set_title("ocsvm pred test")
    plot3d(ax, x_test, ocsvm.predict(x_test))

    plt.show()

    deep_svdd = DeepSVDD(3)
    deep_svdd.fit(x_train, y_train)
    y_pred = deep_svdd.decision_function(x_test)
    print(y_pred)
    #    print(y_pred)
    print(f"roc_auc_score deep_svdd: {roc_auc_score(y_test, y_pred)}")

    fig = plt.figure()

    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.set_title("train set")
    plot3d(ax, x_train, y_train)

    ax = fig.add_subplot(2, 2, 2, projection="3d")
    ax.set_title("deep_svdd pred train")
    plot3d(ax, x_train, deep_svdd.predict(x_train))

    ax = fig.add_subplot(2, 2, 3, projection="3d")
    ax.set_title("test set")
    plot3d(ax, x_test, y_test)

    ax = fig.add_subplot(2, 2, 4, projection="3d")
    ax.set_title("deep_svdd pred test")
    plot3d(ax, x_test, deep_svdd.predict(x_test))

    plt.show()


def ex2():
    data = loadmat("cardio.mat")  # for lab attendant, the file is gitignored

    #    print([k for k in data])
    # print(type(data["X"]))
    # print(data["X"].shape, data["y"].shape)
    X = cast(np.ndarray, data["X"])
    Y = cast(np.ndarray, data["y"])[:, 0]

    TRAIN_RATIO = 0.4
    x_train, x_test, y_train, y_test = train_test_split(X, Y, train_size=TRAIN_RATIO)
    """
    directly from the docs



          Parameters
    ----------
    kernel : {'linear', 'poly', 'rbf', 'sigmoid', 'precomputed'} or callable,  \
        default='rbf'
         Specifies the kernel type to be used in the algorithm.
         If none is given, 'rbf' will be used. If a callable is given it is
         used to precompute the kernel matrix.


    gamma : {'scale', 'auto'} or float, default='scale'
        Kernel coefficient for 'rbf', 'poly' and 'sigmoid'.

        - if ``gamma='scale'`` (default) is passed then it uses
          1 / (n_features * X.var()) as value of gamma,
        - if 'auto', uses 1 / n_features
        - if float, must be non-negative.

        .. versionchanged:: 0.22
           The default value of ``gamma`` changed from 'auto' to 'scale'.

    nu : float, default=0.5
        An upper bound on the fraction of training
        errors and a lower bound of the fraction of support
        vectors. Should be in the interval (0, 1]. By default 0.5
        will be taken.
    """
    parameters = {
        "svm__kernel": ("linear", "poly", "rbf", "sigmoid"),
        "svm__gamma": ("scale", "auto", *np.arange(0.05, 1.0, 0.05)),
        "svm__nu": np.arange(0.05, 1.0, 0.05),
    }

    pipeline = Pipeline([("scaler", StandardScaler()), ("svm", OneClassSVM())])
    grid_search = GridSearchCV(
        pipeline,
        param_grid=parameters,
        scoring=lambda est, x, y: balanced_accuracy_score(
            y, np.where(est.predict(x) == -1, 1, 0)
        ),
    )
    grid_search.fit(x_train, y_train)  # it takes a very looooong time
    print(
        f"params:{grid_search.best_params_}, roc_auc_score:{grid_search.score(x_test, y_test)}"
    )
    # params:{'svm__gamma': 'scale', 'svm__kernel': 'rbf', 'svm__nu': np.float64(0.3)}, roc_auc_score:0.8338131068422353


def ex3():
    data = loadmat("shuttle.mat")  # for lab attendant, the file is gitignored
    x = cast(np.ndarray, data["X"])
    y = cast(np.ndarray, data["y"]).ravel()

    TEST_RATIO = 0.5
    CONTAMINATION = y.mean()
    EPOCHS = 20
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
    )
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    n_features = x_train.shape[1]

    ocsvm = OCSVM(contamination=CONTAMINATION)
    ocsvm.fit(x_train)
    print(
        f"ocsvm: "
        f"ba:{balanced_accuracy_score(y_test, ocsvm.predict(x_test))}, "
        f"roc_auc_score:{roc_auc_score(y_test, ocsvm.decision_function(x_test))}"
    )

    deep_svdd = DeepSVDD(
        n_features,
        contamination=CONTAMINATION,
        epochs=EPOCHS,
        verbose=0,
        random_state=RANDOM_SEED,
    )
    deep_svdd.fit(x_train)
    print(
        f"deep_svdd: "
        f"ba:{balanced_accuracy_score(y_test, deep_svdd.predict(x_test))}, "
        f"roc_auc_score:{roc_auc_score(y_test, deep_svdd.decision_function(x_test))}"
    )

    architectures = [
        [16, 8],
        [32, 16],
        [128, 64, 32],
        [256, 128, 64, 32],
    ]

    for arch in architectures:
        deep_svdd = DeepSVDD(
            n_features,
            contamination=CONTAMINATION,
            epochs=EPOCHS,
            verbose=0,
            random_state=RANDOM_SEED,
            hidden_neurons=arch,
        )
        deep_svdd.fit(x_train)
        print(
            f"deep_svdd {arch}: "
            f"ba:{balanced_accuracy_score(y_test, deep_svdd.predict(x_test))}, "
            f"roc_auc_score:{roc_auc_score(y_test, deep_svdd.decision_function(x_test))}"
        )
    """ it takes again a ling time
        ocsvm: ba:0.9755343358133792, roc_auc_score:0.9923187993136735
        deep_svdd: ba:0.8544567914881311, roc_auc_score:0.971922449259564
        deep_svdd [16, 8]: ba:0.9313828653289191, roc_auc_score:0.9932452758308778
        deep_svdd [32, 16]: ba:0.858287806059984, roc_auc_score:0.9849353250353698
        deep_svdd [128, 64, 32]: ba:0.5197852787226472, roc_auc_score:0.6246596989500313
        deep_svdd [256, 128, 64, 32]: ba:0.8364691841509326, roc_auc_score:0.9711933631425735
    """


def main() -> None:
    np.random.seed(RANDOM_SEED)
    # ex1()
    # ex2()
    ex3()
    # ex4()
