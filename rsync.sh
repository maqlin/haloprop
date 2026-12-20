rsync -av \
  --exclude '.git' \
  --exclude 'config/params.json' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude '*.so' \
  --exclude '*.o[0-9]*' \
  --exclude '*.e[0-9]*' \
  sirius:/home/maqlin/proj_fun/ \
  /Users/maqinglin/Desktop/Research/proj_fun/haloprop/
