from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.paginator import Paginator
from django.db.models import Q
from django.conf import settings
import os
import pickle

from adminapp.models import Dataset
from mainapp.models import mainModel

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

# ML MODELS
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


# =====================================================
# DASHBOARD
# =====================================================

def admin_dash(request):
    return render(request, 'adminapp/admin-dash.html')


def allusers(request):
    all_users = mainModel.objects.filter(Q(status="accepted") | Q(status="restricted"))
    paginator = Paginator(all_users, 5)
    page_number = request.GET.get('page')
    post = paginator.get_page(page_number)
    return render(request, 'adminapp/admin-allusers.html', {'allusers': post})


def pending_users(request):
    pendingusers = mainModel.objects.filter(status="pending")
    paginator = Paginator(pendingusers, 5)
    page_number = request.GET.get('page')
    post = paginator.get_page(page_number)
    return render(request, 'adminapp/admin-pendingusers.html', {'details': post})


# =====================================================
# DATASET VIEW / UPLOAD
# =====================================================

def view_data(request):
    data = Dataset.objects.order_by('-data_id').first()
    if not data:
        messages.warning(request, "No dataset uploaded yet.")
        return redirect('admin_dash')

    df = pd.read_csv(data.data_set.path)
    table = df.to_html(table_id='data_table')
    return render(request, "adminapp/admin-view.html", {"data": table})


def upload_data(request):
    if request.method == 'POST':
        dataset = request.FILES['data']
        Dataset.objects.create(data_set=dataset)
        messages.success(request, "Dataset uploaded successfully.")
        return redirect('view_dataset')

    return render(request, 'adminapp/admin-upload.html')


# =====================================================
# COMMON DATA PREPARATION
# =====================================================

def prepare_data(data):
    df = pd.read_csv(data.data_set.path)

    df['NUMBER OF PREV CESAREAN'] = df['NUMBER OF PREV CESAREAN'].astype('object')

    encoder = pickle.load(open(os.path.join(settings.BASE_DIR, 'encoder.pkl'), 'rb'))
    y_encoder = pickle.load(open(os.path.join(settings.BASE_DIR, 'y_encoder.pkl'), 'rb'))

    X = encoder.transform(df.drop(['TYPE OF BIRTH    '], axis=1))
    Y = y_encoder.transform(df[['TYPE OF BIRTH    ']])

    return train_test_split(X, Y, test_size=0.2, random_state=42)


# =====================================================
# GENERIC MODEL RUNNER (SAFE VERSION)
# =====================================================

def run_model(request, id, model_class, prefix, algo_name, redirect_url):
    data = Dataset.objects.get(data_id=id)
    x_train, x_test, y_train, y_test = prepare_data(data)

    # Train model fresh every time (No pickle dependency errors)
    model = model_class()
    model.fit(x_train, y_train)

    prediction = model.predict(x_test)

    # Store metrics
    setattr(data, f"{prefix}_accuracy", accuracy_score(y_test, prediction))
    setattr(data, f"{prefix}_precision", precision_score(y_test, prediction, average='macro'))
    setattr(data, f"{prefix}_recall", recall_score(y_test, prediction, average='macro'))
    setattr(data, f"{prefix}_f1_score", f1_score(y_test, prediction, average='macro'))
    setattr(data, f"{prefix}_algo", algo_name)

    data.save()

    messages.success(request, f"{algo_name} executed successfully.")
    return redirect(redirect_url)


# =====================================================
# ALGORITHM EXECUTION
# =====================================================

def ada_runalgo(request, id):
    return run_model(request, id, GradientBoostingClassifier, 'ad', 'Gradient Boost', 'ad')


def dt_runalgo(request, id):
    return run_model(request, id, DecisionTreeClassifier, 'dt', 'Decision Tree', 'dt')


def rf_runalgo(request, id):
    return run_model(request, id, RandomForestClassifier, 'rf', 'Random Forest', 'rf')


def svm_runalgo(request, id):
    return run_model(request, id, SVC, 'svm', 'SVM', 'svm')


def knn_runalgo(request, id):
    return run_model(request, id, KNeighborsClassifier, 'knn', 'KNN', 'knn')


def xg_runalgo(request, id):
    return run_model(request, id, XGBClassifier, 'xg', 'XG Boost', 'xg')


def lr_runalgo(request, id):
    return run_model(request, id, LogisticRegression, 'lr', 'Logistic Regression', 'lr')


# =====================================================
# USER MANAGEMENT
# =====================================================

def allow(request, id):
    user = mainModel.objects.get(sno=id)
    user.status = "accepted"
    user.save()
    messages.success(request, 'User accepted')
    return redirect('pending_users')


def reject(request, id):
    user = mainModel.objects.get(sno=id)
    user.status = "rejected"
    user.save()
    messages.warning(request, 'User rejected')
    return redirect('pending_users')


def change_status(request, id):
    user = mainModel.objects.get(sno=id)
    user.status = "restricted" if user.status == "accepted" else "accepted"
    user.save()
    return redirect('all_users')


def delete(request, id):
    user = mainModel.objects.get(sno=id)
    user.delete()
    messages.info(request, 'User deleted')
    return redirect('all_users')


# =====================================================
# ALGORITHM COMPARISON PAGE
# =====================================================

def analysis(request):
    data = Dataset.objects.order_by('-data_id').first()

    if not data:
        messages.warning(request, "Upload dataset first.")
        return redirect('view_dataset')

    try:
        context = {
            'ad_a': data.ad_accuracy * 100,
            'ad_p': data.ad_precision * 100,
            'ad_r': data.ad_recall * 100,
            'ad_f': data.ad_f1_score * 100,

            'xg_a': data.xg_accuracy * 100,
            'xg_p': data.xg_precision * 100,
            'xg_r': data.xg_recall * 100,
            'xg_f': data.xg_f1_score * 100,

            'lr_a': data.lr_accuracy * 100,
            'lr_p': data.lr_precision * 100,
            'lr_r': data.lr_recall * 100,
            'lr_f': data.lr_f1_score * 100,

            'svm_a': data.svm_accuracy * 100,
            'svm_p': data.svm_precision * 100,
            'svm_r': data.svm_recall * 100,
            'svm_f': data.svm_f1_score * 100,

            'dt_a': data.dt_accuracy * 100,
            'dt_p': data.dt_precision * 100,
            'dt_r': data.dt_recall * 100,
            'dt_f': data.dt_f1_score * 100,

            'rf_a': data.rf_accuracy * 100,
            'rf_p': data.rf_precision * 100,
            'rf_r': data.rf_recall * 100,
            'rf_f': data.rf_f1_score * 100,

            'knn_a': data.knn_accuracy * 100,
            'knn_p': data.knn_precision * 100,
            'knn_r': data.knn_recall * 100,
            'knn_f': data.knn_f1_score * 100,
        }

        return render(request, 'adminapp/admin-algocomp.html', context)

    except AttributeError:
        messages.warning(request, "Run all algorithms first to compare results.")
        return redirect('view_dataset')
    # =====================================================
# ALGORITHM PAGE LOADERS
# =====================================================

def logistic_reggression(request):
    data = Dataset.objects.order_by('-data_id').first()
    return render(request, 'adminapp/admin-logistic-reggression.html', {'data': data})


def dectree(request):
    data = Dataset.objects.order_by('-data_id').first()
    return render(request, 'adminapp/admin-dectree.html', {'data': data})


def svm(request):
    data = Dataset.objects.order_by('-data_id').first()
    return render(request, 'adminapp/admin-svm.html', {'data': data})


def knn(request):
    data = Dataset.objects.order_by('-data_id').first()
    return render(request, 'adminapp/admin-knn.html', {'data': data})


def rf(request):
    data = Dataset.objects.order_by('-data_id').first()
    return render(request, 'adminapp/admin-random-forest.html', {'data': data})


def ada_boost(request):
    data = Dataset.objects.order_by('-data_id').first()
    return render(request, 'adminapp/admin-ada-boost.html', {'data': data})


def xg_boost(request):
    data = Dataset.objects.order_by('-data_id').first()
    return render(request, 'adminapp/admin-xg-boost.html', {'data': data})