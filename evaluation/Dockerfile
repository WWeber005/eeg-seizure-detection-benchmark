FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ARG LDAP_USERNAME
ARG LDAP_UID
ARG LDAP_GROUPNAME
ARG LDAP_GID

RUN groupadd "${LDAP_GROUPNAME}" --gid "${LDAP_GID}" \
    && useradd -m -s /bin/bash \
       -g "${LDAP_GROUPNAME}" \
       -u "${LDAP_UID}" "${LDAP_USERNAME}"

COPY evaluate_predictions.py .

USER ${LDAP_USERNAME}

ENTRYPOINT ["python", "/app/evaluate_predictions.py"]