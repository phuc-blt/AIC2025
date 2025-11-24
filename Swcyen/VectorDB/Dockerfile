FROM ubuntu:20.04

RUN apt update

RUN apt install -y wget tar ant subversion python3 python3-pip make openjdk-19-jdk


# ENV JAVA_HOME=/opt/jdk-21
# ENV PATH="$JAVA_HOME/bin:$PATH"

WORKDIR /app

COPY . /app

RUN cd /app/jcc && \
    python3 setup.py build && \
    python3 setup.py install

RUN cd /app/lucene-java-9.4.1 && \
    make && \
    make install
