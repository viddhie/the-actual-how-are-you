import os

# Workers — 1 is enough for free tier, prevents memory issues
workers = 1

# Threads — handles multiple requests without extra processes
threads = 2

# Timeout — 120s prevents "worker timeout" errors (your friend's issue!)
timeout = 120

# Keep-alive
keepalive = 5

# Bind to port from environment (Render sets this)
port = os.environ.get('PORT', '5000')
bind = f'0.0.0.0:{port}'

# Logging
accesslog = '-'
errorlog  = '-'
loglevel  = 'info'
