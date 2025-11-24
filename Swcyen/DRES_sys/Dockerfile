FROM gradle:7.6-jdk17 AS builder
WORKDIR /app
COPY DRES/ .
RUN cd /dres-src && \
    chmod +x ./gradlew && \
    ./gradlew distTar && \
    mkdir dres-dist && \
    cd dres-dist && \
    tar xf ../backend/build/distributions/dres-dist.tar

RUN ./gradlew distZip --no-daemon

FROM openjdk:17-jdk-slim
WORKDIR /dres
COPY --from=builder /app/backend/build/distributions/dres-backend-*.zip /tmp/dres.zip
RUN apt-get update && apt-get install -y unzip && \
    unzip /tmp/dres.zip -d /opt && \
    mv /opt/dres-backend-*/* /dres
