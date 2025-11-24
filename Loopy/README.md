- Task: DFN5B, SigLIP, LONG, EVA, SIGLIP2

- Status:
    + Completed: 
        + Converted all to FastAPI
        + All components are running
    + In progress:
        + Qdrant is not yet complete

- Test API
    + Endpoint: http://<host>:<port>/predict?text=<your_input_text>
    + Ex: http://0.0.0.0:8397/predict?text="cat walking red"

- Postman link for testing API: https://app.getpostman.com/join-team?invite_code=8835de94c84cfb679c52b9221fa0ae38e1ffa500268f8424ce37f0ba5f1d5833&target_code=ec6ccf06a18986952417c91f65d63924


# LOCAL
- Path: `/home/huy/AIC_image`

## Kea
- Restart kea service: `sudo systemctl restart kea-dhcp4`
- Check status: `sudo systemctl status kea-dhcp4`
- Check log: `/var/log/kea/kea-dhcp4.log`
- Check current dhcp lease: `/var/lib/kea/kea-leases4.csv`
- Config file: `/etc/kea/kea-dhcp4.conf`

## NGINX
- Check status: `sudo systemctl status nginx`
- Restart: `sudo systemctl restart nginx`
- Check configuration: `sudo nginx -t`
- Config file: `/etc/nginx/nginx.conf`

IP dhcp server: 192.168.106.110/24
Gateway: 192.168.106.110