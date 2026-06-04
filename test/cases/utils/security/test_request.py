#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
msmodelslim.utils.security.request 模块的单元测试
"""
from unittest.mock import MagicMock, patch

import pytest
import requests

from msmodelslim.utils.exception import SecurityError
from msmodelslim.utils.security import request as req_module


class TestIsAllowedIp:
    def test_is_allowed_ipv4_return_true_when_loopback(self):
        assert req_module._is_allowed_ipv4("127.0.0.1") is True

    def test_is_allowed_ipv4_return_true_when_private(self):
        assert req_module._is_allowed_ipv4("10.0.0.1") is True
        assert req_module._is_allowed_ipv4("192.168.1.1") is True

    def test_is_allowed_ipv4_return_false_when_public(self):
        assert req_module._is_allowed_ipv4("8.8.8.8") is False

    def test_is_allowed_ipv4_return_false_when_invalid(self):
        assert req_module._is_allowed_ipv4("not-an-ip") is False

    def test_is_allowed_ipv6_return_true_when_loopback(self):
        assert req_module._is_allowed_ipv6("::1") is True

    def test_is_allowed_ipv6_return_true_when_link_local(self):
        assert req_module._is_allowed_ipv6("fe80::1") is True

    def test_is_allowed_ipv6_return_false_when_public(self):
        assert req_module._is_allowed_ipv6("2001:4860:4860::8888") is False

    def test_is_allowed_ipv6_return_false_when_invalid(self):
        assert req_module._is_allowed_ipv6("bad-ipv6") is False


class TestNormalizeHost:
    def test_normalize_host_return_compressed_when_ipv6(self):
        assert req_module._normalize_host("2001:0db8:0000:0000:0000:ff00:0042:8329") == "2001:db8::ff00:42:8329"

    def test_normalize_host_return_unchanged_when_hostname(self):
        assert req_module._normalize_host("localhost") == "localhost"


class TestValidateSafeHost:
    def test_validate_safe_host_raise_security_error_when_empty(self):
        with pytest.raises(SecurityError, match="cannot be empty"):
            req_module.validate_safe_host("")

    def test_validate_safe_host_return_localhost_when_localhost(self):
        assert req_module.validate_safe_host("localhost") == "localhost"

    def test_validate_safe_host_return_loopback_when_127(self):
        assert req_module.validate_safe_host("127.0.0.1") == "127.0.0.1"

    def test_validate_safe_host_return_ipv6_loopback_when_bracketed(self):
        assert req_module.validate_safe_host("[::1]") == "::1"

    def test_validate_safe_host_return_private_when_rfc1918(self):
        assert req_module.validate_safe_host("10.1.2.3") == "10.1.2.3"

    def test_validate_safe_host_raise_security_error_when_public_ip(self):
        with pytest.raises(SecurityError, match="not allowed"):
            req_module.validate_safe_host("8.8.8.8")

    def test_validate_safe_host_return_host_when_dns_resolves_private(self):
        with patch("socket.getaddrinfo") as mock_gai:
            mock_gai.return_value = [
                (2, 1, 6, "", ("192.168.0.10", 0)),
            ]
            assert req_module.validate_safe_host("internal.host") == "internal.host"

    def test_validate_safe_host_raise_security_error_when_dns_unresolvable(self):
        with patch("socket.getaddrinfo", side_effect=OSError("fail")):
            with pytest.raises(SecurityError, match="not allowed"):
                req_module.validate_safe_host("evil.example.com")


class TestValidateSafeEndpoint:
    def test_validate_safe_endpoint_raise_security_error_when_empty(self):
        with pytest.raises(SecurityError, match="cannot be empty"):
            req_module.validate_safe_endpoint("")

    def test_validate_safe_endpoint_raise_security_error_when_no_leading_slash(self):
        with pytest.raises(SecurityError, match="must start with"):
            req_module.validate_safe_endpoint("api/v1")

    def test_validate_safe_endpoint_raise_security_error_when_path_traversal(self):
        with pytest.raises(SecurityError, match="invalid path"):
            req_module.validate_safe_endpoint("/api/../secret")

    def test_validate_safe_endpoint_raise_security_error_when_double_slash(self):
        with pytest.raises(SecurityError, match="invalid path"):
            req_module.validate_safe_endpoint("//api")

    def test_validate_safe_endpoint_raise_security_error_when_invalid_chars(self):
        with pytest.raises(SecurityError, match="invalid characters"):
            req_module.validate_safe_endpoint("/api?x=1")

    def test_validate_safe_endpoint_return_path_when_valid(self):
        assert req_module.validate_safe_endpoint("/v1/models") == "/v1/models"


class TestBuildSafeUrl:
    def test_build_safe_url_return_http_url_when_localhost(self):
        url = req_module.build_safe_url("127.0.0.1", 8080, "/health")
        assert url == "http://127.0.0.1:8080/health"

    def test_build_safe_url_wrap_ipv6_when_ipv6_host(self):
        url = req_module.build_safe_url("::1", 8000, "/ping")
        assert url == "http://[::1]:8000/ping"

    def test_build_safe_url_raise_security_error_when_invalid_scheme(self):
        with pytest.raises(SecurityError, match="Invalid URL scheme"):
            req_module.build_safe_url("127.0.0.1", 80, "/x", scheme="ftp")


class TestSafeGet:
    def test_safe_get_return_response_when_valid_url(self):
        mock_resp = MagicMock()
        with patch("requests.get", return_value=mock_resp) as mock_get:
            resp = req_module.safe_get("http://127.0.0.1:8080/health")
        assert resp is mock_resp
        mock_get.assert_called_once()

    def test_safe_get_raise_security_error_when_invalid_scheme(self):
        with pytest.raises(SecurityError, match="Invalid URL scheme"):
            req_module.safe_get("file:///etc/passwd")

    def test_safe_get_raise_security_error_when_unsafe_hostname(self):
        with pytest.raises(SecurityError, match="not safe"):
            req_module.safe_get("http://8.8.8.8/health")

    def test_safe_get_wrap_security_error_when_validate_host_fails(self):
        with patch.object(req_module, "validate_safe_host", side_effect=SecurityError("bad host")):
            with pytest.raises(SecurityError, match="not safe"):
                req_module.safe_get("http://127.0.0.1/x")


class TestSafePost:
    def test_safe_post_return_response_when_valid_url(self):
        mock_resp = MagicMock()
        with patch("requests.post", return_value=mock_resp) as mock_post:
            resp = req_module.safe_post("http://127.0.0.1:8080/submit", json={"k": "v"})
        assert resp is mock_resp
        mock_post.assert_called_once()

    def test_safe_post_raise_security_error_when_invalid_scheme(self):
        with pytest.raises(SecurityError, match="Invalid URL scheme"):
            req_module.safe_post("gopher://127.0.0.1/x")

    def test_safe_post_raise_security_error_when_unsafe_hostname(self):
        with pytest.raises(SecurityError, match="not safe"):
            req_module.safe_post("http://1.2.3.4/x")
