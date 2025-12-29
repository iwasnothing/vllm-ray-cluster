# 1. Create a 32GB file
sudo fallocate -l 32G /swapfile

# 2. Set permissions
sudo chmod 600 /swapfile

# 3. Format as swap
sudo mkswap /swapfile

# 4. Turn it on
sudo swapon /swapfile

# 5. Verify it exists
free -h
