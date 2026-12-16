FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV ESL_DIR=/app/A-Transparent-AI-Assurance-and-Benchmarking-Framework-for-EEG-Seizure-Detection-on-TUSZ-main
ENV LOOKAROUND_DIR=/app/lookaroundnet-main

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# RCP : ton utilisateur EPFL dans l'image, pour pouvoir lire et écrire sur le scratch
ARG LDAP_USERNAME
ARG LDAP_UID
ARG LDAP_GROUPNAME
ARG LDAP_GID
RUN groupadd ${LDAP_GROUPNAME} --gid ${LDAP_GID}
RUN useradd -m -s /bin/bash -g ${LDAP_GROUPNAME} -u ${LDAP_UID} ${LDAP_USERNAME}

COPY . .
RUN chmod +x run_esl.sh run_lookaround.sh \
    && chown -R ${LDAP_USERNAME}:${LDAP_GROUPNAME} /app

USER ${LDAP_USERNAME}

VOLUME ["/app/data"]

CMD ["bash", "/app/run_esl.sh"]