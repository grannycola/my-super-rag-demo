FROM nginx:alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY nginx.ssl.conf /etc/nginx/nginx.ssl.conf
COPY docker-entrypoint.sh /docker-entrypoint-ssl.sh
RUN chmod +x /docker-entrypoint-ssl.sh
COPY index.html style.css app.js markdown.js intro.js onboarding.js metrics.json og-image.png linkedin-preview.jpg header-faces.png robots.txt /usr/share/nginx/html/
ENTRYPOINT ["/docker-entrypoint-ssl.sh"]
