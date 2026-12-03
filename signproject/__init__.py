"""
Django project package initialization.
Configures PyMySQL as the MySQLdb driver for MySQL 8.x connectivity.
"""

try:
    import pymysql

    if getattr(pymysql, "version_info", (0,)) < (1, 4, 6):
        pymysql.version_info = (2, 2, 1, "final", 0)
    pymysql.install_as_MySQLdb()
except ImportError:
    pass
