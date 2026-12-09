from django.urls import path
from users.views import *

urlpatterns = [
    path('userhome/', userhome, name='userhome'),
    path('userlivetracker/', userlivetracker, name='userlivetracker'),
    path('manuallivetrackers/', manuallivetrackers, name='manuallivetrackers'),
]